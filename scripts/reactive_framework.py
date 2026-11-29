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
    p_mm: float, p_model_raw: float, horizon_min: int, alpha_gain: float = 1.0
) -> float:
    """De-shrink LightGBM alpha residual: p_amp = clip(p_mm + gain*(p_model_raw - p_mm)), then apply live temp."""
    p_raw = min(0.995, max(0.005, float(p_mm) + float(alpha_gain) * (float(p_model_raw) - float(p_mm))))
    temp = 0.93 if horizon_min >= 15 else 0.95
    z = math.log(p_raw / (1.0 - p_raw))
    return 1.0 / (1.0 + math.exp(-temp * z))


@register
class V38Strategy(V37Strategy):
    """v3.8.1: De-shrunk alpha probability (alpha_gain) + alpha-tilt gate + real-time 30s anti-knife."""

    kind = "v38"

    def _effective_p_up(self, data: Input) -> float:
        if self.spec.alpha_gain != 1.0 and math.isfinite(data.taker_p):
            return amplify_alpha_prob(
                data.taker_mm, data.p_model_raw, data.horizon_min, self.spec.alpha_gain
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
                    "dd_30s": round(float(side_dd), 5) if isinstance(side_dd, (int, float)) else None,
                    "cross_rel": round(side_rel, 5) if side_rel is not None else None,
                    "v15_bps": round(v15_bps, 3) if v15_bps is not None else None,
                },
            ),
            "",
            passed,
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


def _mode_line(spec: StrategySpec) -> str:
    if not spec.enabled:
        mark, mode = "⏸", "关闭"
    elif spec.live and spec.taker:
        mark, mode = "💵", "实盘"
    elif spec.taker and spec.maker:
        mark, mode = "🟢", "吃单+挂单"
    elif spec.taker:
        mark, mode = "🟢", "吃单"
    elif spec.maker:
        mark, mode = "🟡", "挂单"
    else:
        mark, mode = "👀", "只看"
    stake = ""
    if spec.enabled and (spec.taker or spec.maker):
        stake = f" ${spec.stake_usd:.0f}"
    return f"{mark} {spec.symbol} {spec.horizon_min}m {mode}{stake}"


def format_startup(run_tag: str, specs: list[StrategySpec]) -> str:
    """One process, one line per strategy. Live is a strategy switch, not a separate service."""
    head = "实盘" if any(spec.live for spec in specs) else "纸盘"
    lines = "\n".join(_mode_line(spec) for spec in specs)
    return f"🚀 {head} {run_tag} 已启动\n{lines}"


def format_no_order(window: str, reason: str, forecast: Forecast | None = None) -> str:
    """Summary card when a window ends without an order, including model forecast."""
    if forecast is None:
        return f"⚪ {window}\n未下单 · {reason}"
    parts = [f"预测 {_side_mark(forecast.side)} {forecast.side} {forecast.p_model * 100:.1f}%"]
    if forecast.ask is not None:
        parts.append(f"卖价 {forecast.ask * 100:.0f}¢")
    if forecast.alpha_tilt is not None:
        parts.append(f"倾斜 {forecast.alpha_tilt * 100:+.1f}¢")
    if forecast.ev is not None:
        parts.append(f"边际 {forecast.ev * 100:+.1f}¢")
    return f"⚪ {window}\n{' · '.join(parts)}\n未下单 · {reason}"


def format_live_fill(
    window: str,
    side: str,
    *,
    executed: bool,
    status: str,
    filled_usdc: float = 0.0,
    avg_px: float | None = None,
    reason: str = "",
) -> str:
    """Telegram line for a framework live order. The paper line is sent separately."""
    if executed:
        px = f"{float(avg_px):.3f}" if avg_px is not None else "?"
        return f"💵 实盘 {window}\n{_side_mark(side)} {side} ${filled_usdc:.2f} @{px}"
    return f"⚪ 实盘未成交 {window}\n{_side_mark(side)} {side} {status}: {reason[:80]}"


def format_entry(
    window: str,
    side: str,
    px: float,
    spent: float,
    p_model: float,
    ev_c: float,
    slip_c: float,
    secs_left: float | None = None,
) -> str:
    lines = [
        f"{_side_mark(side)} {window}",
        f"吃 {side} @{px * 100:.1f}¢ · ${spent:.0f}",
        f"📊 模型 {p_model * 100:.0f}% · 边际 {ev_c:+.1f}¢ · 滑点 {slip_c:+.1f}¢",
    ]
    if secs_left is not None:
        lines.append(f"⏱ 剩余 {secs_left:.0f}s")
    return "\n".join(lines)


def format_maker_fill(window: str, side: str, px: float, stake: float, ev_c: float) -> str:
    return (
        f"{_side_mark(side)} {window}\n"
        f"挂 {side} @{px * 100:.1f}¢ · ${stake:.0f}\n"
        f"📊 边际 {ev_c:+.1f}¢"
    )


def format_exit(
    window: str, channel: str, side: str | None, reason: str, pnl: float, px: float
) -> str:
    side_txt = f" {_side_mark(side)} {side}" if side else ""
    return (
        f"{_pnl_mark(pnl)} {window}\n"
        f"{channel}{reason}{side_txt}\n"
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
) -> str:
    if outcome == "UP":
        result = "📈 收涨"
    else:
        result = "📉 收跌"
    lines = [
        f"{_pnl_mark(round_pnl)} {window} {result}",
        f"本局 💰 ${round_pnl:+.2f}",
    ]
    if taker_n:
        lines.append(f"吃单 {taker_w}胜{taker_l}负 ${taker_pnl:+.2f}")
    if maker_n:
        lines.append(f"挂单 {maker_w}胜{maker_l}负 ${maker_pnl:+.2f}")
    lines.append(f"📊 累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}")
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
) -> str:
    lines = [f"🕒 近30分钟 · {run_tag}"]
    parts: list[str] = []
    if opened:
        parts.append(f"🆕 新开 {opened} 笔")
    if period_w or period_l:
        parts.append(f"{_pnl_mark(period_pnl)} 结算 {period_w}胜{period_l}负 ${period_pnl:+.2f}")
    lines.append(" · ".join(parts) if parts else "💤 没有新开仓，也没有新结算")
    lines.append(f"📊 累计 {cum_w}胜{cum_l}负 ${cum_pnl:+.2f}")
    if maker_w or maker_l:
        lines.append(f"🟡 挂单累计 {maker_w}胜{maker_l}负 ${maker_pnl:+.2f}")
    return "\n".join(lines)
