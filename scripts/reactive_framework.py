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

from predict.strategies.reactive_inplay import polymarket_fee
from scripts.reactive_platform import StrategySpec

# Entry price and model edge are the same measurement twice: the price paid in a binary *is*
# the odds demanded. The 45-62c band that looked profitable over the last day was -0.2% over
# 24h, so the band stays at HEAD's width and these stay knobs, not verdicts.
P_MODEL_MIN = 0.58
P_MM_MIN = 0.56
V15_MIN_BPS = 0.0
MIN_ENTRY_PRICE = 0.25
MAX_ENTRY_PRICE = 0.75
# v3.9: a re-quote may not chase. A signal that fired at 57c and gets re-shot at 69c is not
# a late entry, it is a different bet -- and p_model mirrors the price, so its own EV keeps
# reading positive the whole way up.
REQUOTE_DRIFT_CAP_C = 1.0
MAX_EV_THRESHOLD = 0.20
ALPHA_TILT_MIN = 0.003
MAX_DRAWDOWN_30S = 0.05
CROSS_REL_MIN = -0.07
BLACKOUT_HOURS_UTC = {2, 3}

_REGISTRY: dict[str, type[Strategy]] = {}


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


def _side_block(
    side: str,
    *,
    ev: float,
    p_side: float,
    ask: float,
    ret3: float,
    ret_ok: bool,
    alpha_ok: bool,
    alpha_tilt: float | None,
    alpha_tilt_min: float,
    knife_ok: bool,
    dd_30s: float | None,
    max_drawdown_30s: float,
    cross_rel_ok: bool,
    cross_rel: float | None,
    cross_rel_min: float,
    momentum_ok: bool,
    dp_model_60s: float | None,
    book_ok: bool,
    ob_imb: float | None,
    threshold: float,
    max_ev: float,
    p_model_min: float,
    p_mm_side: float | None = None,
    p_mm_min: float = 0.0,
    min_entry_price: float = MIN_ENTRY_PRICE,
    max_entry_price: float = MAX_ENTRY_PRICE,
) -> tuple[int, str]:
    """Gates in the order a missed entry should be explained. Disabled checks are omitted."""
    rows: list[tuple[bool, str]] = [
        (
            min_entry_price <= ask <= max_entry_price,
            f"{side} 卖价 {ask * 100:.0f}¢，不在 {min_entry_price * 100:.0f}-{max_entry_price * 100:.0f}¢",
        ),
        (p_side >= p_model_min, f"{side} 模型 {p_side * 100:.1f}% < {p_model_min * 100:.0f}%"),
    ]
    if p_mm_side is not None and p_mm_min > 0.0:
        rows.append(
            (
                p_mm_side >= p_mm_min,
                f"{side} 先验 {p_mm_side * 100:.1f}% < {p_mm_min * 100:.0f}%",
            )
        )
    if alpha_tilt is not None:
        rows.append(
            (
                alpha_ok,
                f"{side} 倾斜 {alpha_tilt * 100:+.1f}¢ < {alpha_tilt_min * 100:.1f}¢",
            )
        )
    if dd_30s is not None:
        rows.append(
            (
                knife_ok,
                f"{side} 30秒回撤 {abs(dd_30s) * 100:.1f}¢ 超过 {max_drawdown_30s * 100:.0f}¢",
            )
        )
    if cross_rel is not None:
        rows.append(
            (
                cross_rel_ok,
                f"{side} 相对强弱 {cross_rel * 100:+.1f}¢ < {cross_rel_min * 100:+.1f}¢",
            )
        )
    rows.append((ev >= threshold, f"{side} 边际 {ev * 100:+.1f}¢ < {threshold * 100:.1f}¢"))
    rows.append((ev <= max_ev, f"{side} 边际 {ev * 100:.1f}¢ 超过 {max_ev * 100:.0f}¢"))
    rows.append((ret_ok, f"{side} 3秒 {ret3:+.0f}bp，反向超过 8bp"))
    if dp_model_60s is not None:
        rows.append((momentum_ok, f"{side} 60秒模型动量 {dp_model_60s * 100:+.1f}¢"))
    if ob_imb is not None:
        rows.append((book_ok, f"{side} 盘口失衡 {ob_imb:+.2f}"))
    passed = 0
    for ok, reason in rows:
        if not ok:
            return passed, reason
        passed += 1
    return passed, ""


def taker_entry_decision(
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
    min_entry_price: float = MIN_ENTRY_PRICE,
    max_entry_price: float = MAX_ENTRY_PRICE,
    *,
    p_mm_up: float | None = None,
    p_mm_min: float = 0.0,
    alpha_tilt_up: float | None = None,
    alpha_tilt_min: float = ALPHA_TILT_MIN,
    dd_30s_up: float | None = None,
    dd_30s_down: float | None = None,
    max_drawdown_30s: float = MAX_DRAWDOWN_30S,
    cross_rel_up: float | None = None,
    cross_rel_min: float = CROSS_REL_MIN,
) -> tuple[tuple[str, float, float] | None, str, int]:
    """Return ``(signal, block_reason, gates_passed)``.

    A signal is the same v3.8 decision as before. When neither side passes, the
    reason is the first failed gate of the side that got further.
    """
    up_ev = p_up - up_ask - polymarket_fee(up_ask, fee)
    down_ev = 1.0 - p_up - down_ask - polymarket_fee(down_ask, fee)
    momentum_ok = (dp_model_60s is None) or (dp_model_60s > -0.01)
    book_ok = (ob_imb is None) or (ob_imb > -0.1)
    up_alpha = None if alpha_tilt_up is None else alpha_tilt_up
    down_alpha = None if alpha_tilt_up is None else -alpha_tilt_up
    up_rel = None if cross_rel_up is None else cross_rel_up
    down_rel = None if cross_rel_up is None else -cross_rel_up
    up_mm = None if p_mm_up is None else p_mm_up
    down_mm = None if p_mm_up is None else (1.0 - p_mm_up)
    common = dict(
        ret3=ret3,
        momentum_ok=momentum_ok,
        dp_model_60s=dp_model_60s,
        book_ok=book_ok,
        ob_imb=ob_imb,
        threshold=threshold,
        max_ev=max_ev,
        p_model_min=p_model_min,
        p_mm_min=p_mm_min,
        min_entry_price=min_entry_price,
        max_entry_price=max_entry_price,
        alpha_tilt_min=alpha_tilt_min,
        max_drawdown_30s=max_drawdown_30s,
        cross_rel_min=cross_rel_min,
    )
    up_passed, up_reason = _side_block(
        "UP",
        ev=up_ev,
        p_side=p_up,
        p_mm_side=up_mm,
        ask=up_ask,
        ret_ok=ret3 >= -8,
        alpha_ok=up_alpha is None or up_alpha >= alpha_tilt_min,
        alpha_tilt=up_alpha,
        knife_ok=dd_30s_up is None or dd_30s_up >= -max_drawdown_30s,
        dd_30s=dd_30s_up,
        cross_rel_ok=up_rel is None or up_rel >= cross_rel_min,
        cross_rel=up_rel,
        **common,
    )
    down_passed, down_reason = _side_block(
        "DOWN",
        ev=down_ev,
        p_side=1.0 - p_up,
        p_mm_side=down_mm,
        ask=down_ask,
        ret_ok=ret3 <= 8,
        alpha_ok=down_alpha is None or down_alpha >= alpha_tilt_min,
        alpha_tilt=down_alpha,
        knife_ok=dd_30s_down is None or dd_30s_down >= -max_drawdown_30s,
        dd_30s=dd_30s_down,
        cross_rel_ok=down_rel is None or down_rel >= cross_rel_min,
        cross_rel=down_rel,
        **common,
    )
    if up_reason == "" and up_ev >= down_ev:
        return ("UP", up_ask, up_ev), "", up_passed
    if down_reason == "" and down_ev > up_ev:
        return ("DOWN", down_ask, down_ev), "", down_passed
    if up_reason == "":
        return None, down_reason, down_passed
    if down_reason == "":
        return None, up_reason, up_passed
    if up_passed > down_passed or (up_passed == down_passed and up_ev >= down_ev):
        return None, up_reason, up_passed
    return None, down_reason, down_passed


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
    min_entry_price: float = MIN_ENTRY_PRICE,
    max_entry_price: float = MAX_ENTRY_PRICE,
    *,
    p_mm_up: float | None = None,
    p_mm_min: float = 0.0,
    alpha_tilt_up: float | None = None,
    alpha_tilt_min: float = ALPHA_TILT_MIN,
    dd_30s_up: float | None = None,
    dd_30s_down: float | None = None,
    max_drawdown_30s: float = MAX_DRAWDOWN_30S,
    cross_rel_up: float | None = None,
    cross_rel_min: float = CROSS_REL_MIN,
) -> tuple[str, float, float] | None:
    """v3.11 gate: prior p_mm floor + LightGBM alpha alignment + anti-knife + cross-book strength."""
    signal, _reason, _passed = taker_entry_decision(
        p_up,
        up_ask,
        down_ask,
        fee,
        threshold,
        ret3,
        dp_model_60s,
        ob_imb,
        p_model_min,
        max_ev,
        min_entry_price,
        max_entry_price,
        p_mm_up=p_mm_up,
        p_mm_min=p_mm_min,
        alpha_tilt_up=alpha_tilt_up,
        alpha_tilt_min=alpha_tilt_min,
        dd_30s_up=dd_30s_up,
        dd_30s_down=dd_30s_down,
        max_drawdown_30s=max_drawdown_30s,
        cross_rel_up=cross_rel_up,
        cross_rel_min=cross_rel_min,
    )
    return signal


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
class Forecast:
    """Directional probability call for a tick, recorded even when no order is sent."""

    side: str
    p_model: float
    p_mm: float
    alpha_tilt: float | None = None
    ask: float | None = None
    ev: float | None = None


@dataclass(frozen=True)
class Output:
    """What the strategy wants. The framework confirms, fills, stores, and pushes."""

    taker: TakerIntent | None = None
    maker: MakerIntent | None = None
    exit_taker: ExitIntent | None = None
    exit_maker: ExitIntent | None = None
    halt: bool = False
    skip_reason: str = ""
    skip_passed: int = 0
    forecast: Forecast | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


class Push:
    """Outbound text. A strategy ``note`` in extra is appended; other keys stay in the DB."""

    def __init__(self, emit: Callable[[str], None], *, enabled: bool = True) -> None:
        self._emit = emit
        self.enabled = enabled

    def send(self, text: str, extra: Mapping[str, Any] | None = None) -> None:
        if not self.enabled:
            return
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


def _build_forecast(
    *,
    p_up: float,
    p_mm_up: float,
    raw_alpha_up: float | None,
    yes_ask: float | None,
    no_ask: float | None,
    fee_rate: float,
    preferred_side: str | None = None,
) -> Forecast | None:
    if not (math.isfinite(p_up) and math.isfinite(p_mm_up)):
        return None
    side = preferred_side if preferred_side in ("UP", "DOWN") else ("UP" if p_up >= 0.5 else "DOWN")
    p_side = p_up if side == "UP" else (1.0 - p_up)
    p_mm_side = p_mm_up if side == "UP" else (1.0 - p_mm_up)
    tilt_side = None if raw_alpha_up is None else (raw_alpha_up if side == "UP" else -raw_alpha_up)
    ask = yes_ask if side == "UP" else no_ask
    ev = (p_side - ask - float(polymarket_fee(ask, fee_rate))) if ask is not None else None
    return Forecast(
        side=side,
        p_model=p_side,
        p_mm=p_mm_side,
        alpha_tilt=tilt_side,
        ask=ask,
        ev=ev,
    )


@register
class V37Strategy(Strategy):
    """The live reactive taker/maker rules, without feeds, fills, or storage."""

    kind = "v37"

    def _forecast_from_data(
        self, data: Input, *, preferred_side: str | None = None
    ) -> Forecast | None:
        return _build_forecast(
            p_up=data.taker_p,
            p_mm_up=data.taker_mm,
            raw_alpha_up=data.p_model_raw - data.taker_mm,
            yes_ask=data.yes_ask,
            no_ask=data.no_ask,
            fee_rate=data.fee_rate,
            preferred_side=preferred_side,
        )

    def on_tick(self, data: Input) -> Output:
        exit_taker = self._exit_taker(data)
        exit_maker = self._exit_maker(data)
        if self._blackout(data):
            return Output(
                exit_taker=exit_taker,
                halt=True,
                skip_reason=f"UTC {data.hour_utc}点不进场",
                forecast=self._forecast_from_data(data),
            )
        taker, reason, passed = self._classify(data)
        forecast = self._forecast_from_data(
            data, preferred_side=taker.side if taker is not None else None
        )
        return Output(
            taker=taker,
            maker=self._maker(data),
            exit_taker=exit_taker,
            exit_maker=exit_maker,
            skip_reason=reason,
            skip_passed=passed,
            forecast=forecast,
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

    def _blackout_hours(self) -> set[int]:
        raw = self.spec.extra.get("blackout_utc_hours")
        if isinstance(raw, (list, tuple, set)):
            parsed: set[int] = set()
            for item in raw:
                if isinstance(item, (int, float)) and math.isfinite(float(item)):
                    parsed.add(int(item) % 24)
            return parsed
        return BLACKOUT_HOURS_UTC

    def _blackout(self, data: Input) -> bool:
        return self._flat_entry_slot(data) and data.hour_utc in self._blackout_hours()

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

    def _classify(self, data: Input) -> tuple[TakerIntent | None, str, int]:
        if not self._flat_entry_slot(data):
            return None, "", 0
        if data.yes_ask is None or data.no_ask is None:
            return None, "没有卖价", 0
        threshold = taker_threshold(data.symbol, data.last_close_ts > 0, self.spec.taker_min_ev)
        dp = data.dp_up if data.taker_p >= 0.5 else data.dp_down
        ob = data.ob_up if data.taker_p >= 0.5 else data.ob_down
        signal, reason, passed = taker_entry_decision(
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
            min_entry_price=self.spec.min_entry_price,
            max_entry_price=self.spec.max_entry_price,
            alpha_tilt_up=None,
        )
        if signal is None:
            return None, reason, passed
        side, ask, ev = signal
        return (
            TakerIntent(
                side,
                ask,
                ev,
                data.taker_mm if side == "UP" else 1.0 - data.taker_mm,
                data.taker_p if side == "UP" else 1.0 - data.taker_p,
            ),
            "",
            passed,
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


def amplify_alpha_prob(
    p_mm: float,
    p_model_raw: float,
    horizon_min: int,
    alpha_gain: float = 1.0,
    temp: float | None = None,
) -> float:
    """De-shrink LightGBM alpha residual: p_amp = clip(p_mm + gain*(p_model_raw - p_mm)), then apply live temp."""
    p_raw = min(0.995, max(0.005, float(p_mm) + float(alpha_gain) * (float(p_model_raw) - float(p_mm))))
    eff_temp = (
        float(temp)
        if temp is not None and math.isfinite(float(temp)) and float(temp) > 0.0
        else (0.93 if horizon_min >= 15 else 0.95)
    )
    z = math.log(p_raw / (1.0 - p_raw))
    return 1.0 / (1.0 + math.exp(-eff_temp * z))


def _cur1m_guard_ok(
    data: Input, side: str, cur1m_min_bps: float | None
) -> tuple[bool, float | None, str]:
    """Phase-3 G6a causal intra-1m anti-reversal guard: block entries when current 1m bar moves against side."""
    raw = data.extra.get("cur_1m_ret_bps")
    val = float(raw) if isinstance(raw, (int, float)) and math.isfinite(float(raw)) else None
    if cur1m_min_bps is None or val is None:
        return True, val, ""
    signed = val if side == "UP" else -val
    if signed < cur1m_min_bps:
        return False, signed, f"{side} 当分1m动量 {signed:+.1f}bp < {cur1m_min_bps:+.1f}bp"
    return True, signed, ""


@register
class V38Strategy(V37Strategy):
    """v3.8.1+: De-shrunk alpha probability (alpha_gain/prob_temp) + alpha-tilt + 30s anti-knife + G6a cur1m."""

    kind = "v38"

    def _prob_temp(self) -> float | None:
        raw = self.spec.extra.get("prob_temp")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)) and float(raw) > 0.0:
            return float(raw)
        return None

    def _cur1m_min_bps(self) -> float | None:
        raw = self.spec.extra.get("cur1m_min_bps")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            return float(raw)
        return None

    def _effective_p_up(self, data: Input) -> float:
        temp_override = self._prob_temp()
        if (self.spec.alpha_gain != 1.0 or temp_override is not None) and math.isfinite(data.taker_p):
            return amplify_alpha_prob(
                data.taker_mm,
                data.p_model_raw,
                data.horizon_min,
                self.spec.alpha_gain,
                temp=temp_override,
            )
        return data.taker_p

    def _forecast_from_data(
        self, data: Input, *, preferred_side: str | None = None
    ) -> Forecast | None:
        return _build_forecast(
            p_up=self._effective_p_up(data),
            p_mm_up=data.taker_mm,
            raw_alpha_up=data.p_model_raw - data.taker_mm,
            yes_ask=data.yes_ask,
            no_ask=data.no_ask,
            fee_rate=data.fee_rate,
            preferred_side=preferred_side,
        )

    def _classify(self, data: Input) -> tuple[TakerIntent | None, str, int]:
        if not self._flat_entry_slot(data):
            return None, "", 0
        if data.yes_ask is None or data.no_ask is None:
            return None, "没有卖价", 0
        v15_raw = data.extra.get("v15_bps")
        v15_bps = float(v15_raw) if isinstance(v15_raw, (int, float)) else None
        if (
            self.spec.v15_min_bps > 0.0
            and v15_bps is not None
            and math.isfinite(v15_bps)
            and v15_bps < self.spec.v15_min_bps
        ):
            return None, f"低波动 v15={v15_bps:.2f}bp < {self.spec.v15_min_bps:.1f}bp", 0
        threshold = taker_threshold(data.symbol, data.last_close_ts > 0, self.spec.taker_min_ev)
        raw_alpha_up = data.p_model_raw - data.taker_mm
        p_up = self._effective_p_up(data)
        dd_up = data.extra.get("dd_30s_up")
        dd_dn = data.extra.get("dd_30s_down")
        dd_up_f = float(dd_up) if isinstance(dd_up, (int, float)) else None
        dd_dn_f = float(dd_dn) if isinstance(dd_dn, (int, float)) else None
        cross_rel_raw = data.extra.get("cross_rel_up")
        cross_rel_f = float(cross_rel_raw) if isinstance(cross_rel_raw, (int, float)) else None
        signal, reason, passed = taker_entry_decision(
            p_up,
            data.yes_ask,
            data.no_ask,
            data.fee_rate,
            threshold,
            data.ret3_bps,
            p_model_min=self.spec.p_model_min,
            max_ev=self.spec.max_ev,
            min_entry_price=self.spec.min_entry_price,
            max_entry_price=self.spec.max_entry_price,
            p_mm_up=data.taker_mm,
            p_mm_min=self.spec.p_mm_min,
            alpha_tilt_up=raw_alpha_up,
            alpha_tilt_min=self.spec.alpha_tilt_min,
            dd_30s_up=dd_up_f,
            dd_30s_down=dd_dn_f,
            max_drawdown_30s=self.spec.max_drawdown_30s,
            cross_rel_up=cross_rel_f,
            cross_rel_min=self.spec.cross_rel_min,
        )
        if signal is None:
            return None, reason, passed
        side, ask, ev = signal
        c1m_ok, c1m_signed, c1m_reason = _cur1m_guard_ok(data, side, self._cur1m_min_bps())
        if not c1m_ok:
            return None, c1m_reason, passed
        side_alpha = raw_alpha_up if side == "UP" else -raw_alpha_up
        side_dd = dd_up if side == "UP" else dd_dn
        side_rel = (
            None
            if cross_rel_f is None
            else (cross_rel_f if side == "UP" else -cross_rel_f)
        )
        return (
            TakerIntent(
                side,
                ask,
                ev,
                data.taker_mm if side == "UP" else 1.0 - data.taker_mm,
                p_up if side == "UP" else 1.0 - p_up,
                extra={
                    "alpha_tilt": round(side_alpha, 5),
                    "alpha_gain": self.spec.alpha_gain,
                    "prob_temp": self._prob_temp(),
                    "dd_30s": round(float(side_dd), 5) if isinstance(side_dd, (int, float)) else None,
                    "cross_rel": round(side_rel, 5) if side_rel is not None else None,
                    "v15_bps": round(v15_bps, 3) if v15_bps is not None else None,
                    "cur1m_signed_bps": round(c1m_signed, 3) if c1m_signed is not None else None,
                },
            ),
            "",
            passed,
        )


@register
class BsHtf5mStrategy(V37Strategy):
    """v3.12: Model-free Black-Scholes dislocation + 15m HTF CLOB direction alignment for 5m."""

    kind = "bs-htf-5m"

    def _p_bs_up(self, data: Input) -> float:
        raw = data.extra.get("p_bs")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            return float(raw)
        return float(data.taker_mm)

    def _min_secs_left(self) -> float:
        raw = self.spec.extra.get("min_secs_left", 45.0)
        return float(raw) if isinstance(raw, (int, float)) else 45.0

    def _htf_mid_min(self) -> float:
        raw = self.spec.extra.get("htf_mid_min", 0.55)
        return float(raw) if isinstance(raw, (int, float)) else 0.55

    def _flat_entry_slot(self, data: Input) -> bool:
        spec = self.spec
        return (
            spec.taker
            and data.open_taker_side is None
            and not data.pending_taker
            and data.in_entry_window
            and not data.taker_stopped
            and data.taker_entries < self._entry_limit()
            and data.secs_left >= self._min_secs_left()
            and (data.taker_entries == 0 or data.secs_left >= 240.0)
            and (data.last_close_ts == 0.0 or data.ts - data.last_close_ts >= 90.0)
        )

    def _forecast_from_data(
        self, data: Input, *, preferred_side: str | None = None
    ) -> Forecast | None:
        p_bs = self._p_bs_up(data)
        return _build_forecast(
            p_up=p_bs,
            p_mm_up=p_bs,
            raw_alpha_up=None,
            yes_ask=data.yes_ask,
            no_ask=data.no_ask,
            fee_rate=data.fee_rate,
            preferred_side=preferred_side,
        )

    def _classify(self, data: Input) -> tuple[TakerIntent | None, str, int]:
        if not self._flat_entry_slot(data):
            return None, "", 0
        if data.yes_ask is None or data.no_ask is None:
            return None, "没有卖价", 0
        htf_raw = data.extra.get("htf_mid")
        if not isinstance(htf_raw, (int, float)) or not math.isfinite(float(htf_raw)):
            return None, "缺少15m参考中价", 0
        htf_mid = float(htf_raw)
        htf_min = self._htf_mid_min()
        p_bs_up = self._p_bs_up(data)
        if not math.isfinite(p_bs_up):
            return None, "缺少BS理论概率", 0
        threshold = taker_threshold(data.symbol, data.last_close_ts > 0, self.spec.taker_min_ev)
        lo_px, hi_px = self.spec.min_entry_price, self.spec.max_entry_price
        max_ev = self.spec.max_ev
        c1m_raw = self.spec.extra.get("cur1m_min_bps")
        cur1m_min_bps = (
            float(c1m_raw)
            if isinstance(c1m_raw, (int, float)) and math.isfinite(float(c1m_raw))
            else None
        )

        def _eval(
            side: str, p_side: float, ask: float, htf_ok: bool, ret_ok: bool
        ) -> tuple[int, str, float]:
            ev = p_side - ask - float(polymarket_fee(ask, data.fee_rate))
            c1m_ok, _c1m_s, c1m_reason = _cur1m_guard_ok(data, side, cur1m_min_bps)
            checks = [
                (
                    lo_px <= ask <= hi_px,
                    f"{side} 卖价 {ask * 100:.0f}¢，不在 {lo_px * 100:.0f}-{hi_px * 100:.0f}¢",
                ),
                (htf_ok, f"{side} 15m中价 {htf_mid * 100:.1f}¢ 未共振"),
                (ev >= threshold, f"{side} BS边际 {ev * 100:+.1f}¢ < {threshold * 100:.1f}¢"),
                (ev <= max_ev, f"{side} BS边际 {ev * 100:.1f}¢ 超过 {max_ev * 100:.0f}¢"),
                (ret_ok, f"{side} 3秒 {data.ret3_bps:+.0f}bp，反向超过 8bp"),
            ]
            if cur1m_min_bps is not None:
                checks.append((c1m_ok, c1m_reason))
            passed = 0
            for ok, reason in checks:
                if not ok:
                    return passed, reason, ev
                passed += 1
            return passed, "", ev

        up_p, up_r, up_ev = _eval(
            "UP", p_bs_up, data.yes_ask, htf_mid >= htf_min, data.ret3_bps >= -8.0
        )
        dn_p, dn_r, dn_ev = _eval(
            "DOWN", 1.0 - p_bs_up, data.no_ask, htf_mid <= (1.0 - htf_min), data.ret3_bps <= 8.0
        )
        chosen: tuple[str, float, float, float, int] | None = None
        if up_r == "" and (dn_r != "" or up_ev >= dn_ev):
            chosen = ("UP", data.yes_ask, up_ev, p_bs_up, up_p)
        elif dn_r == "":
            chosen = ("DOWN", data.no_ask, dn_ev, 1.0 - p_bs_up, dn_p)
        if chosen is None:
            if up_p > dn_p or (up_p == dn_p and up_ev >= dn_ev):
                return None, up_r, up_p
            return None, dn_r, dn_p
        side, ask, ev, p_side, passed = chosen
        return (
            TakerIntent(
                side,
                ask,
                ev,
                p_side,
                p_side,
                extra={
                    "signal_kind": self.kind,
                    "p_bs": round(p_side, 5),
                    "htf_mid": round(htf_mid, 4),
                },
            ),
            "",
            passed,
        )


@register
class HiFav15mStrategy(V37Strategy):
    """v3.12: High-confidence [75-85c] + cross-book strength fallback for untraded 15m windows."""

    kind = "hi-fav-15m"

    def _max_secs_left(self) -> float:
        raw = self.spec.extra.get("max_secs_left", 450.0)
        return float(raw) if isinstance(raw, (int, float)) else 450.0

    def _p_bs_up(self, data: Input) -> float:
        raw = data.extra.get("p_bs")
        if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
            return float(raw)
        return float(data.taker_mm)

    def _flat_entry_slot(self, data: Input) -> bool:
        return super()._flat_entry_slot(data) and data.secs_left <= self._max_secs_left()

    def _classify(self, data: Input) -> tuple[TakerIntent | None, str, int]:
        if not self._flat_entry_slot(data):
            return None, "", 0
        if data.yes_ask is None or data.no_ask is None:
            return None, "没有卖价", 0
        lo_px, hi_px = self.spec.min_entry_price, self.spec.max_entry_price
        cr_raw = data.extra.get("cross_rel_up")
        cr_up = (
            float(cr_raw)
            if isinstance(cr_raw, (int, float)) and math.isfinite(float(cr_raw))
            else None
        )
        p_bs_up = self._p_bs_up(data)
        floor_raw = self.spec.extra.get("p_bs_floor_gap")
        p_bs_floor_gap = float(floor_raw) if isinstance(floor_raw, (int, float)) else None
        c1m_raw = self.spec.extra.get("cur1m_min_bps")
        cur1m_min_bps = (
            float(c1m_raw)
            if isinstance(c1m_raw, (int, float)) and math.isfinite(float(c1m_raw))
            else None
        )

        def _eval(
            side: str, ask: float, cr: float | None, p_bs_s: float, ret_ok: bool
        ) -> tuple[int, str, float]:
            ev = p_bs_s - ask - float(polymarket_fee(ask, data.fee_rate))
            cr_min = self.spec.cross_rel_min
            c1m_ok, _c1m_s, c1m_reason = _cur1m_guard_ok(data, side, cur1m_min_bps)
            checks: list[tuple[bool, str]] = [
                (
                    lo_px <= ask <= hi_px,
                    f"{side} 卖价 {ask * 100:.0f}¢，不在 {lo_px * 100:.0f}-{hi_px * 100:.0f}¢",
                ),
                (
                    cr is None or cr >= cr_min,
                    f"{side} 相对强弱 {(cr or 0.0) * 100:+.1f}¢ < {cr_min * 100:+.1f}¢",
                ),
                (ret_ok, f"{side} 3秒 {data.ret3_bps:+.0f}bp，反向超过 5bp"),
            ]
            if cur1m_min_bps is not None:
                checks.append((c1m_ok, c1m_reason))
            if p_bs_floor_gap is not None:
                gap = p_bs_s - ask
                checks.append(
                    (
                        gap >= p_bs_floor_gap,
                        f"{side} BS差 {gap * 100:+.1f}¢ < {p_bs_floor_gap * 100:+.1f}¢",
                    )
                )
            passed = 0
            for ok, reason in checks:
                if not ok:
                    return passed, reason, ev
                passed += 1
            return passed, "", ev

        up_p, up_r, up_ev = _eval("UP", data.yes_ask, cr_up, p_bs_up, data.ret3_bps >= -5.0)
        dn_cr = None if cr_up is None else -cr_up
        dn_p, dn_r, dn_ev = _eval("DOWN", data.no_ask, dn_cr, 1.0 - p_bs_up, data.ret3_bps <= 5.0)
        chosen: tuple[str, float, float, float, float | None, int] | None = None
        if up_r == "" and (dn_r != "" or data.yes_ask >= data.no_ask):
            chosen = ("UP", data.yes_ask, up_ev, p_bs_up, cr_up, up_p)
        elif dn_r == "":
            chosen = ("DOWN", data.no_ask, dn_ev, 1.0 - p_bs_up, dn_cr, dn_p)
        if chosen is None:
            if up_p > dn_p or (up_p == dn_p and up_ev >= dn_ev):
                return None, up_r, up_p
            return None, dn_r, dn_p
        side, ask, ev, p_bs_s, side_cr, passed = chosen
        return (
            TakerIntent(
                side,
                ask,
                ev,
                p_bs_s,
                p_bs_s,
                extra={
                    "signal_kind": self.kind,
                    "cross_rel": round(side_cr, 5) if side_cr is not None else None,
                    "p_bs_gap": round(p_bs_s - ask, 5),
                },
            ),
            "",
            passed,
        )


@register
class AlmachStrategy(V37Strategy):
    """Almach 复现策略适配器：高概率强侧 Maker（74-95c）+ 极少数高动量 Taker 狙击。

    规避开盘前 30s/60s 逆向选择失血区，采用 0% 手续费被动强侧挂单吸收散户彩票偏好；
    仅在现货 3s/5s 动量与公允价值边际同时共振时触发高确信度 Taker 单。
    """

    kind = "almach"

    def _almach_cfg(self) -> Any:
        from predict.strategies.almach.config import AlmachConfig

        preset_name = self.spec.extra.get("preset", "enhanced")
        base = (
            AlmachConfig.preset(str(preset_name))
            if isinstance(preset_name, str)
            else AlmachConfig()
        )
        overrides: dict[str, Any] = {}
        for key in (
            "min_elapsed_5m",
            "min_elapsed_15m",
            "stop_new_entry_secs_left",
            "fav_min_px",
            "fav_max_px",
            "fav_min_prob",
            "fav_min_edge",
            "flb_strength",
            "flb_max_boost",
            "cancel_ret3_bps",
            "taker_min_ret3_bps",
            "taker_min_slope_5s",
            "forbid_same_side_knife",
        ):
            if key in self.spec.extra:
                val = self.spec.extra[key]
                overrides[key] = bool(val) if isinstance(getattr(base, key), bool) else float(val)
        return replace(base, **overrides) if overrides else base

    def _fair_up(self, data: Input, cfg: Any) -> float:
        from predict.strategies.almach.engine import clamp_prob, estimate_flb_fair_prob

        p_bs_raw = data.extra.get("p_bs")
        p_bs = (
            float(p_bs_raw)
            if isinstance(p_bs_raw, (int, float)) and math.isfinite(float(p_bs_raw))
            else float(data.taker_mm)
        )
        p_base = 0.5 * (clamp_prob(p_bs) + clamp_prob(data.p_entry))
        mid_yes = None
        if data.yes_bid is not None and data.yes_ask is not None:
            mid_yes = 0.5 * (data.yes_bid + data.yes_ask)
        dur = float(data.horizon_min) * 60.0
        elapsed = max(0.0, dur - data.secs_left)
        elapsed_ratio = min(1.0, elapsed / dur) if dur > 0 else 0.0
        return estimate_flb_fair_prob(
            p_base_up=p_base,
            market_mid_up=mid_yes,
            elapsed_ratio=elapsed_ratio,
            cfg=cfg,
        )

    def _in_almach_window(self, data: Input, cfg: Any) -> bool:
        dur = float(data.horizon_min) * 60.0
        elapsed = max(0.0, dur - data.secs_left)
        return (
            elapsed >= cfg.min_elapsed_for(data.horizon_min)
            and data.secs_left >= cfg.stop_new_entry_secs_left
        )

    def _forecast_from_data(
        self, data: Input, *, preferred_side: str | None = None
    ) -> Forecast | None:
        cfg = self._almach_cfg()
        p_up = self._fair_up(data, cfg)
        return _build_forecast(
            p_up=p_up,
            p_mm_up=data.taker_mm,
            raw_alpha_up=p_up - data.taker_mm,
            yes_ask=data.yes_ask,
            no_ask=data.no_ask,
            fee_rate=data.fee_rate,
            preferred_side=preferred_side,
        )

    def _exit_maker(self, data: Input) -> ExitIntent | None:
        # Almach 遵循 100% Buy-Only 原则，不在 CLOB 主动砸盘卖出
        return None

    def _classify(self, data: Input) -> tuple[TakerIntent | None, str, int]:
        if not self._flat_entry_slot(data):
            return None, "", 0
        cfg = self._almach_cfg()
        if not self._in_almach_window(data, cfg):
            return None, "Almach 开盘静默/尾盘保护期", 0
        if data.yes_ask is None or data.no_ask is None:
            return None, "没有卖价", 0

        p_up = self._fair_up(data, cfg)
        lo_px, hi_px = self.spec.min_entry_price, self.spec.max_entry_price
        threshold = max(self.spec.taker_min_ev, cfg.taker_min_ev)

        def _eval(
            side: str, p_side: float, ask: float, ret3_s: float, slope_s: float
        ) -> tuple[int, str, float]:
            ev = p_side - ask - float(polymarket_fee(ask, data.fee_rate))
            checks = [
                (
                    lo_px <= ask <= hi_px,
                    f"{side} 卖价 {ask * 100:.0f}¢，不在 {lo_px * 100:.0f}-{hi_px * 100:.0f}¢",
                ),
                (
                    p_side >= self.spec.p_model_min,
                    f"{side} 公允 {p_side * 100:.1f}% < {self.spec.p_model_min * 100:.0f}%",
                ),
                (
                    ret3_s >= cfg.taker_min_ret3_bps,
                    f"{side} 3秒动量 {ret3_s:+.1f}bp < {cfg.taker_min_ret3_bps:.1f}bp",
                ),
                (
                    slope_s >= cfg.taker_min_slope_5s,
                    f"{side} 5秒斜率 {slope_s:+.2f} < {cfg.taker_min_slope_5s:.2f}",
                ),
                (ev >= threshold, f"{side} 净边际 {ev * 100:+.1f}¢ < {threshold * 100:.1f}¢"),
                (
                    ev <= self.spec.max_ev,
                    f"{side} 净边际 {ev * 100:.1f}¢ > {self.spec.max_ev * 100:.0f}¢",
                ),
            ]
            passed = 0
            for ok, reason in checks:
                if not ok:
                    return passed, reason, ev
                passed += 1
            return passed, "", ev

        up_p, up_r, up_ev = _eval("UP", p_up, data.yes_ask, data.ret3_bps, data.slope_5s)
        dn_p, dn_r, dn_ev = _eval("DOWN", 1.0 - p_up, data.no_ask, -data.ret3_bps, -data.slope_5s)
        chosen: tuple[str, float, float, float, int] | None = None
        if up_r == "" and (dn_r != "" or up_ev >= dn_ev):
            chosen = ("UP", data.yes_ask, up_ev, p_up, up_p)
        elif dn_r == "":
            chosen = ("DOWN", data.no_ask, dn_ev, 1.0 - p_up, dn_p)
        if chosen is None:
            if up_p > dn_p or (up_p == dn_p and up_ev >= dn_ev):
                return None, up_r, up_p
            return None, dn_r, dn_p
        side, ask, ev, p_side, passed = chosen
        return (
            TakerIntent(
                side,
                ask,
                ev,
                data.taker_mm if side == "UP" else 1.0 - data.taker_mm,
                p_side,
                extra={"signal_kind": self.kind, "flb_fair": round(p_side, 5)},
            ),
            "",
            passed,
        )

    def _maker(self, data: Input) -> MakerIntent | None:
        spec = self.spec
        cfg = self._almach_cfg()
        if not (
            spec.maker
            and self._in_almach_window(data, cfg)
            and not data.pending_maker
            and data.open_maker_side is None
            and data.maker_fills < spec.max_maker_fills
            and data.ts - data.last_maker_ts >= data.maker_cooldown
            and data.yes_bid is not None
            and data.no_bid is not None
        ):
            return None

        p_up = self._fair_up(data, cfg)
        side = "UP" if p_up >= 0.5 else "DOWN"
        p_side = p_up if side == "UP" else (1.0 - p_up)
        bid = data.yes_bid if side == "UP" else data.no_bid
        ret3_s = data.ret3_bps if side == "UP" else -data.ret3_bps
        if bid is None:
            return None
        if not (cfg.fav_min_px <= bid <= cfg.fav_max_px):
            return None
        if p_side < cfg.fav_min_prob or ret3_s <= -cfg.cancel_ret3_bps:
            return None
        min_edge = max(spec.maker_min_ev, cfg.fav_min_edge)
        ev = p_side - bid
        if ev < min_edge:
            return None
        if (
            cfg.forbid_same_side_knife
            and data.maker_fills >= 1
            and side == data.maker_last_side
            and data.maker_last_px is not None
            and bid < data.maker_last_px + 0.02
        ):
            return None
        return MakerIntent(
            side,
            bid,
            ev,
            p_side,
            extra={"signal_kind": self.kind, "flb_fair": round(p_side, 5)},
        )


def _side_mark(side: str | None) -> str:
    if side == "UP":
        return "🟢"
    if side == "DOWN":
        return "🔴"
    return "⚪"


def _pnl_mark(pnl: float) -> str:
    if pnl > 0:
        return "✅"
    if pnl < 0:
        return "❌"
    return "➖"


def _strat_tag(strategy: str | None) -> str:
    if strategy and strategy.strip():
        return f" [{strategy.strip()}]"
    return ""


def _mode_line(spec: StrategySpec) -> str:
    from scripts.reactive_platform import strategy_label
    from scripts.reactive_portfolio_runtime import is_portfolio_kind

    tag = f" · [{strategy_label(spec)}/{spec.kind}]"
    is_port = is_portfolio_kind(spec.kind)
    if not spec.enabled:
        return f"⏸ {spec.symbol} {spec.horizon_min}m 关闭{tag}"
    if spec.live and is_port and spec.maker:
        live_clip = float(spec.extra.get("live_clip_usd", float(spec.stake_usd)))
        return (
            f"🧪+💰 {spec.symbol} {spec.horizon_min}m "
            f"纸盘${spec.stake_usd:.0f} · 实盘挂单${live_clip:.0f}+Merge{tag}"
        )
    if spec.live and spec.taker:
        return (
            f"🧪+💰 {spec.symbol} {spec.horizon_min}m "
            f"纸盘${spec.stake_usd:.0f} · 实盘跟踪{tag}"
        )
    if is_port:
        mode = "纸盘强侧挂单+Merge" if not spec.taker else "纸盘强侧挂单+动量吃单+Merge"
    elif spec.taker and spec.maker:
        mode = "纸盘吃单+挂单"
    elif spec.taker:
        mode = "纸盘吃单"
    elif spec.maker:
        mode = "纸盘挂单"
    else:
        mode = "只观察"
    stake = f" ${spec.stake_usd:.0f}" if spec.taker or spec.maker else ""
    return f"🧪 {spec.symbol} {spec.horizon_min}m {mode}{stake}{tag}"


def format_startup(
    run_tag: str,
    specs: list[StrategySpec],
    *,
    collateral_usdc: float | None = None,
    available_usdc: float | None = None,
    live_stake_usdc: float | None = None,
) -> str:
    """Paper always keeps running; live is an additional real-money tracking channel."""
    has_live = any(spec.enabled and spec.live for spec in specs)
    head = "🧪 纸盘持续运行 + 💰 实盘跟踪" if has_live else "🧪 纸盘持续运行"
    enabled = sum(spec.enabled for spec in specs)
    live = sum(spec.enabled and spec.live for spec in specs)
    lines = [f"策略 {enabled}启用 · {live}实盘 · {len(specs) - enabled}停用"]
    if collateral_usdc is not None or available_usdc is not None or live_stake_usdc is not None:
        bal = f"{collateral_usdc:.2f}u" if collateral_usdc is not None else "待刷新"
        avail = f"{available_usdc:.2f}u" if available_usdc is not None else "待刷新"
        stake_part = f" · 实盘定额 {live_stake_usdc:.0f}u" if live_stake_usdc is not None else ""
        lines.append(f"💳 实盘余额 {bal} · 可用 {avail}{stake_part}")
    return f"🚀 {head} · {run_tag}\n" + "\n".join(lines)


def format_live_startup(
    *,
    specs: list[StrategySpec],
    collateral_usdc: float | None,
    available_usdc: float | None,
    stake_usdc: float,
) -> str:
    from scripts.reactive_platform import strategy_label
    from scripts.reactive_portfolio_runtime import is_portfolio_kind

    targets = ",".join(
        f"[{strategy_label(spec)}] {spec.symbol} {spec.horizon_min}m"
        for spec in specs
        if spec.enabled
        and spec.live
        and (spec.taker or (is_portfolio_kind(spec.kind) and spec.maker))
    )
    bal = f"{collateral_usdc:.2f}u" if collateral_usdc is not None else "待刷新"
    available = f"{available_usdc:.2f}u" if available_usdc is not None else "待刷新"
    return (
        f"💰 实盘通道已连接 · {targets or '无已启用策略'}\n"
        f"💳 余额 {bal} · 可用 {available} · 定额 {stake_usdc:.2f}u\n"
        "🧪 纸盘继续运行，真实成交/拒单/结算/赎回单独推送"
    )


def format_no_order(
    window: str,
    reason: str,
    forecast: Forecast | None = None,
    *,
    strategy: str | None = None,
) -> str:
    """Compact no-order notice; the console retains the full decision detail."""
    head = f"🧪 纸盘{_strat_tag(strategy)} · ⚪ {window}"
    return f"{head}\n未下单 · {reason}"


def format_live_fill(
    window: str,
    side: str,
    *,
    executed: bool,
    status: str,
    filled_usdc: float = 0.0,
    avg_px: float | None = None,
    reason: str = "",
    strategy: str | None = None,
    paper_px: float | None = None,
    paper_spent: float | None = None,
    p_model: float | None = None,
    ev_c: float | None = None,
    slip_c: float | None = None,
    secs_left: float | None = None,
) -> str:
    """Telegram line for a framework live order, optionally merged with the paper entry."""
    tag = _strat_tag(strategy)
    meta_parts: list[str] = []
    if p_model is not None:
        meta_parts.append(f"模型 {p_model * 100:.0f}%")
    if ev_c is not None:
        meta_parts.append(f"EV {ev_c:+.1f}¢")
    meta_line = f" · {' · '.join(meta_parts)}" if meta_parts else ""
    if executed:
        px = f"{float(avg_px):.3f}" if avg_px is not None else "?"
        return (
            f"💰 实盘成交{tag} · {window}\n"
            f"{_side_mark(side)} {side} ${filled_usdc:.2f} @{px}{meta_line}"
        )
    return (
        f"💰⚠️ 实盘未成交{tag} · {window}\n"
        f"{_side_mark(side)} {side} {status}: {reason[:80]}\n"
        "🧪 纸盘继续运行"
    )


def format_live_settle(
    *,
    window: str,
    outcome: str,
    pnl: float,
    summary: Mapping[str, Any],
    strategy: str | None = None,
    paper_pnl: float | None = None,
) -> str:
    result = "📈 收涨" if outcome == "UP" else "📉 收跌"
    wins = int(summary.get("wins") or 0)
    losses = int(summary.get("losses") or 0)
    cumulative = float(summary.get("realized_pnl_usdc") or 0.0)
    daily = float(summary.get("utc_daily_pnl_usdc") or 0.0)
    paper_note = f" · 🧪 同窗纸盘 ${paper_pnl:+.2f}" if paper_pnl is not None else ""
    return (
        f"{_pnl_mark(pnl)} 💰 实盘结算{_strat_tag(strategy)} · {window} {result}\n"
        f"真实本单 ${pnl:+.2f}{paper_note}\n"
        f"💰 实盘累计 {wins}胜{losses}负 ${cumulative:+.2f} · 今日 ${daily:+.2f}"
    )


def format_live_redeem(symbol: str, collateral_usdc: float | None) -> str:
    bal = f" · 💳 {collateral_usdc:.2f}u" if collateral_usdc is not None else ""
    return f"💰 实盘赎回成功 · {symbol}{bal}"


def format_entry(
    window: str,
    side: str,
    px: float,
    spent: float,
    p_model: float,
    ev_c: float,
    slip_c: float,
    secs_left: float | None = None,
    *,
    strategy: str | None = None,
) -> str:
    return (
        f"🧪 纸盘{_strat_tag(strategy)} · {_side_mark(side)} {window}\n"
        f"模拟吃 {side} @{px * 100:.1f}¢ · ${spent:.0f} · "
        f"模型 {p_model * 100:.0f}% · EV {ev_c:+.1f}¢"
    )


def format_maker_fill(
    window: str,
    side: str,
    px: float,
    stake: float,
    ev_c: float,
    *,
    strategy: str | None = None,
) -> str:
    return (
        f"🧪 纸盘{_strat_tag(strategy)} · {_side_mark(side)} {window}\n"
        f"模拟挂 {side} @{px * 100:.1f}¢ · ${stake:.0f}\n"
        f"📊 边际 {ev_c:+.1f}¢"
    )


def format_exit(
    window: str,
    channel: str,
    side: str | None,
    reason: str,
    pnl: float,
    px: float,
    *,
    strategy: str | None = None,
) -> str:
    side_txt = f" {_side_mark(side)} {side}" if side else ""
    return (
        f"🧪 纸盘{_strat_tag(strategy)} · {_pnl_mark(pnl)} {window}\n"
        f"模拟{channel}{reason}{side_txt}\n"
        f"💰 ${pnl:+.2f} · 平 {px * 100:.1f}¢"
    )


def format_settle(
    *,
    window: str,
    outcome: str,
    round_pnl: float,
    taker_w: int,
    taker_l: int,
    taker_pnl: float,
    taker_n: int,
    maker_w: int,
    maker_l: int,
    maker_pnl: float,
    maker_n: int,
    cum_w: int,
    cum_l: int,
    cum_pnl: float,
    strategy: str | None = None,
) -> str:
    if outcome == "UP":
        result = "📈 收涨"
    else:
        result = "📉 收跌"
    return (
        f"🧪 纸盘{_strat_tag(strategy)} · {_pnl_mark(round_pnl)} {window} {result}\n"
        f"本局 ${round_pnl:+.2f} · 累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}"
    )


def format_strategy_fill(
    *,
    strategy: str,
    window: str,
    side: str,
    role: str,
    tag: str,
    px: float,
    shares: float,
    usdc: float,
    ev_c: float,
    live: bool = False,
) -> str:
    tag_cn = {
        "fav_maker": "强侧挂买",
        "mom_taker": "动量吃买",
        "tp_opp_maker": "反边锁利挂买",
        "flip_maker": "反手挂买",
        "flip_taker": "反手吃买",
    }.get(tag, tag)
    head = f"💰 实盘成交 [{strategy}]" if live else f"🧪 纸盘 [{strategy}]"
    sh_fmt = f"{shares:.2f}" if live else f"{shares:.1f}"
    usdc_fmt = f"{usdc:.2f}" if live else f"{usdc:.1f}"
    return (
        f"{head} · {_side_mark(side)} {window}\n"
        f"{role} {tag_cn} {side} {sh_fmt}股 @{px * 100:.1f}¢ · ${usdc_fmt}\n"
        f"📊 边际 {ev_c:+.1f}¢"
    )


def format_strategy_merge(
    *,
    strategy: str,
    window: str,
    matched_shares: float,
    pair_cost: float,
    released_usdc: float,
    pnl: float,
    live: bool = False,
    tx_hash: str | None = None,
) -> str:
    if live:
        tx_note = f"\n🔗 tx={tx_hash[:14]}..." if tx_hash else ""
        return (
            f"💰🔄 实盘 MERGE [{strategy}] · {window}\n"
            f"配对 {matched_shares:.2f}对 · 对价 {pair_cost:.3f} · 回收 ${released_usdc:.2f}\n"
            f"💵 实盘已实现 ${pnl:+.2f}{tx_note}"
        )
    return (
        f"🧪 纸盘 [{strategy}] · 🔄 盘中 MERGE · {window}\n"
        f"配对 {matched_shares:.1f}对 · 对价 {pair_cost:.3f} · 回收 ${released_usdc:.1f}\n"
        f"💰 已实现 ${pnl:+.2f}"
    )


def format_strategy_settle(
    *,
    strategy: str,
    window: str,
    outcome: str,
    fills_n: int,
    maker_n: int,
    taker_n: int,
    merges_n: int,
    recycled_usdc: float,
    round_pnl: float,
    cum_w: int,
    cum_l: int,
    cum_pnl: float,
    live: bool = False,
    paper_pnl: float | None = None,
) -> str:
    result = "📈 收涨" if outcome == "UP" else "📉 收跌"
    if live:
        paper_note = f" · 🧪 同窗纸盘 ${paper_pnl:+.2f}" if paper_pnl is not None else ""
        lines = [
            f"{_pnl_mark(round_pnl)} 💰 实盘结算 [{strategy}] · {window} {result}",
            f"真实本局 ${round_pnl:+.2f}{paper_note} · 成交 {fills_n}笔 (Maker {maker_n}/Taker {taker_n})",
        ]
        if merges_n:
            lines.append(f"🔄 实盘 Merge {merges_n}次 · 回收 ${recycled_usdc:.2f}")
        lines.append(f"💰 [{strategy}] 实盘累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}")
        return "\n".join(lines)
    lines = [
        f"🧪 纸盘 [{strategy}] · {_pnl_mark(round_pnl)} {window} {result}",
        f"本局 💰 ${round_pnl:+.2f} · 成交 {fills_n}笔 (Maker {maker_n}/Taker {taker_n})",
    ]
    if merges_n:
        lines.append(f"🔄 盘中 Merge {merges_n}次 · 回收 ${recycled_usdc:.1f}")
    lines.append(f"📊 [{strategy}] 累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}")
    return "\n".join(lines)


def format_digest(
    *,
    run_tag: str,
    opened: int,
    period_w: int,
    period_l: int,
    period_pnl: float,
    cum_w: int,
    cum_l: int,
    cum_pnl: float,
    maker_w: int = 0,
    maker_l: int = 0,
    maker_pnl: float = 0.0,
    live_summary: Mapping[str, Any] | None = None,
    strategy_lines: list[str] | None = None,
    stats_lines: list[str] | None = None,
) -> str:
    lines = [f"🕒 Reactive · 近30分钟 · {run_tag}"]
    parts: list[str] = []
    if opened:
        parts.append(f"新开 {opened}")
    if period_w or period_l:
        parts.append(f"结算 {period_w + period_l} · 净 PnL ${period_pnl:+,.2f}")
    lines.append("🧪 " + (" · ".join(parts) if parts else "没有新开仓或结算"))
    if stats_lines is not None:
        lines.extend(stats_lines)
    else:
        lines.append(f"🧪 纸盘累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}")
        if maker_w or maker_l:
            lines.append(f"🧪 挂单累计 {maker_w}胜{maker_l}负 ${maker_pnl:+.2f}")
        if strategy_lines:
            lines.append("📊 分策略战绩")
            lines.extend(strategy_lines)
        if live_summary is not None:
            wins = int(live_summary.get("wins") or 0)
            losses = int(live_summary.get("losses") or 0)
            total = float(live_summary.get("realized_pnl_usdc") or 0.0)
            daily = float(live_summary.get("utc_daily_pnl_usdc") or 0.0)
            lines.append(f"💰 实盘累计 {wins}胜{losses}负 ${total:+.2f} · 今日 ${daily:+.2f}")
    if live_summary is not None:
        open_n = int(live_summary.get("filled_open") or 0)
        open_usdc = float(live_summary.get("open_exposure_usdc") or 0.0)
        bal = live_summary.get("collateral_usdc")
        bal_txt = f"{float(bal):.2f}u" if isinstance(bal, (int, float)) else "待刷新"
        lines.append(f"💰 持仓 {open_n}笔/${open_usdc:.2f} · 余额 {bal_txt}")
    return "\n".join(lines)
