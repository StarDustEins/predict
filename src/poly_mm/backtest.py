"""NautilusTrader 2.0 BacktestEngine harness and latency-ablation suite for poly-mm.

Runs genuine ``nautilus_trader.backtest.BacktestEngine`` simulations with:
- ``Venue("BINANCE")`` (``CurrencyPair`` spot feed) + ``Venue("POLYMARKET")``
  (``BinaryOption`` Up & Down tokens)
- ``StaticLatencyModel`` modeling realistic order/cancel RTT (e.g., 50ms vs 2000ms)
- ``ProbabilityPriceFeeModel`` matching exact 2026 Polymarket taker fee math
  ``Fee = Shares * Theta * p * (1 - p)`` (with 0% maker fee) or optional
  ``PolymarketFeeModel``
- Multi-regime deterministic market generator (Clean Trend, Single Reversal,
  Multi-Flip Whipsaw, Toxic Spot Shock) plus optional historical 1s Binance
  spot JSON ingestion (``--spot-file``).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE, PolymarketFeeModel
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import (
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.model import (
    AccountType,
    AssetClass,
    BinaryOption,
    BookType,
    Currency,
    CurrencyPair,
    InstrumentId,
    Money,
    OmsType,
    OrderSide,
    Price,
    Quantity,
    QuoteTick,
    StrategyId,
    Symbol,
    TraderId,
    Venue,
)

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.ma_regime import (
    ALL_TIMEFRAMES,
    MultiTimeframeMAEngine,
    OHLCBar,
    Timeframe,
)
from poly_mm.pricing import binary_fair_prob_up, round_down_tick
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy

NS_PER_SEC = 1_000_000_000
NS_PER_MS = 1_000_000
BINANCE_VENUE = Venue("BINANCE")
BASE_EPOCH_SEC = 1_735_689_600  # 2025-01-01T00:00:00Z

_DEFAULT_SYNTHETIC_ANCHOR: dict[str, float] = {
    "BTC": 100_000.0,
    "ETH": 2_500.0,
    "SOL": 150.0,
    "XRP": 2.0,
    "DOGE": 0.25,
}


class MarketRegime(StrEnum):
    """Distinct synthetic or historical market microstructure regimes."""

    CLEAN_TREND = "clean_trend"
    SINGLE_REVERSAL = "single_reversal"
    MULTI_FLIP_WHIPSAW = "multi_flip_whipsaw"
    TOXIC_SPOT_SHOCK = "toxic_spot_shock"
    HISTORICAL_SPOT = "historical_spot"


_SYNTHETIC_REGIMES: tuple[MarketRegime, ...] = (
    MarketRegime.CLEAN_TREND,
    MarketRegime.SINGLE_REVERSAL,
    MarketRegime.MULTI_FLIP_WHIPSAW,
    MarketRegime.TOXIC_SPOT_SHOCK,
)


@dataclass(slots=True)
class MarketWindow:
    """Self-contained single binary-option market window with aligned spot + Polymarket ticks."""

    window_idx: int
    condition_id: str
    regime: str
    start_ns: int
    end_ns: int
    spot_open: float
    spot_close: float
    spot_instrument: CurrencyPair
    up_instrument: BinaryOption
    down_instrument: BinaryOption
    ticks: list[QuoteTick]
    winner: str | None = None


def _resolve_window_outcome(window: MarketWindow) -> tuple[str, float, float]:
    """Return ``(winner, payout_up, payout_dn)`` preferring explicit exchange winner."""
    raw_winner = (window.winner or "").strip().lower()
    if raw_winner in {"up", "yes"}:
        return "Up", 1.0, 0.0
    if raw_winner in {"down", "dn", "no"}:
        return "Down", 0.0, 1.0
    if raw_winner == "tie":
        return "Tie", 0.5, 0.5

    if window.spot_open > 0.0 and window.spot_close > 0.0:
        if window.spot_close > window.spot_open:
            return "Up", 1.0, 0.0
        if window.spot_close < window.spot_open:
            return "Down", 0.0, 1.0
        return "Tie", 0.5, 0.5

    # Pure-Poly fallback when spot is unavailable and winner wasn't recorded
    last_up_mid: float | None = None
    last_dn_mid: float | None = None
    for tick in reversed(window.ticks):
        if last_up_mid is None and tick.instrument_id == window.up_instrument.id:
            last_up_mid = 0.5 * (tick.bid_price.as_double() + tick.ask_price.as_double())
        elif last_dn_mid is None and tick.instrument_id == window.down_instrument.id:
            last_dn_mid = 0.5 * (tick.bid_price.as_double() + tick.ask_price.as_double())
        if last_up_mid is not None and last_dn_mid is not None:
            break
    if last_up_mid is not None and last_dn_mid is not None:
        if last_up_mid >= 0.55 and last_up_mid > last_dn_mid:
            return "Up", 1.0, 0.0
        if last_dn_mid >= 0.55 and last_dn_mid > last_up_mid:
            return "Down", 0.0, 1.0
    return "Tie", 0.5, 0.5


@dataclass(slots=True)
class WindowBacktestResult:
    """Per-window execution, inventory, merge, cancel, and exact settlement PnL metrics."""

    window_idx: int
    condition_id: str
    regime: str
    spot_open: float
    spot_close: float
    winner: str
    orders_submitted: int
    sell_orders_submitted: int
    maker_fills: int
    taker_fills: int
    up_bought_shares: float
    dn_bought_shares: float
    merged_shares: float
    cash_recycled: float
    total_cost: float
    total_fees: float
    settlement_payout: float
    net_pnl: float
    flips: int
    cancels_by_reason: dict[str, int] = field(default_factory=dict)
    blocked_by_reason: dict[str, int] = field(default_factory=dict)
    equity_before: float | None = None
    equity_after: float | None = None
    eff_clip_shares: float | None = None
    eff_max_net_shares: float | None = None
    sizing_reason: str | None = None


@dataclass(slots=True)
class RegimeStats:
    """Aggregated performance metrics for a single market regime."""

    regime: str
    windows: int = 0
    wins: int = 0
    losses: int = 0
    flat: int = 0
    net_pnl: float = 0.0
    avg_pnl: float = 0.0
    maker_fills: int = 0
    taker_fills: int = 0
    merged_shares: float = 0.0


@dataclass(slots=True)
class BacktestSummary:
    """Aggregated summary across all simulated windows for one strategy configuration."""

    name: str
    n_windows: int
    cancel_latency_ms: int
    base_latency_ms: int
    total_pnl: float
    avg_window_pnl: float
    max_drawdown: float
    win_rate: float
    winning_windows: int
    losing_windows: int
    flat_windows: int
    orders_submitted: int
    sell_orders_submitted: int
    maker_fills: int
    taker_fills: int
    maker_ratio: float
    total_fees: float
    merged_shares: float
    cash_recycled: float
    total_flips: int
    cancels_by_reason: dict[str, int] = field(default_factory=dict)
    blocked_by_reason: dict[str, int] = field(default_factory=dict)
    regime_breakdown: dict[str, RegimeStats] = field(default_factory=dict)
    windows: list[WindowBacktestResult] = field(default_factory=list)
    initial_bankroll_usdc: float | None = None
    final_equity_usdc: float | None = None
    peak_equity_usdc: float | None = None
    max_drawdown_pct: float | None = None


# ----------------------------------------------------------------------
# Instrument & QuoteTick Helpers
# ----------------------------------------------------------------------


def _make_spot_instrument(symbol: str = "BTC") -> CurrencyPair:
    clean = symbol.strip().upper().removesuffix("USDT")
    pair = f"{clean}USDT"
    base_ccy = Currency.from_str(clean)
    quote_ccy = Currency.from_str("USDT")
    return CurrencyPair(
        instrument_id=InstrumentId(Symbol(pair), BINANCE_VENUE),
        raw_symbol=Symbol(pair),
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        price_precision=2,
        size_precision=4,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.0001"),
        ts_event=0,
        ts_init=0,
    )


def _make_binary_option(
    condition_id: str,
    token_suffix: str,
    outcome: str,
    activation_ns: int,
    expiration_ns: int,
    symbol: str = "BTC",
    interval_mins: int = 5,
    extra_info: dict[str, Any] | None = None,
) -> BinaryOption:
    usdc = Currency.from_str("USDC")
    clean = symbol.strip().upper().removesuffix("USDT")
    slug_tf = (
        f"{interval_mins // 60}h"
        if interval_mins >= 60 and interval_mins % 60 == 0
        else f"{interval_mins}m"
    )
    market_slug = f"{clean.lower()}-updown-{slug_tf}-{activation_ns // NS_PER_SEC}"
    sym = f"{condition_id}-{token_suffix}"
    info: dict[str, Any] = {
        "condition_id": condition_id,
        "market_slug": market_slug,
        "symbol": clean,
        "interval_mins": int(interval_mins),
    }
    if extra_info:
        for k, v in extra_info.items():
            if v is not None:
                info[k] = v
    return BinaryOption(
        instrument_id=InstrumentId(Symbol(sym), POLYMARKET_VENUE),
        raw_symbol=Symbol(sym),
        asset_class=AssetClass.CRYPTOCURRENCY,
        currency=usdc,
        activation_ns=activation_ns,
        expiration_ns=expiration_ns,
        price_precision=2,
        size_precision=2,
        price_increment=Price.from_str("0.01"),
        size_increment=Quantity.from_str("0.01"),
        ts_event=0,
        ts_init=0,
        outcome=outcome,
        description=f"{clean} Up or Down {interval_mins}m ({outcome})",
        info=info,
    )


def _spot_quote(inst_id: InstrumentId, mid: float, ts_ns: int) -> QuoteTick:
    half_spread = max(0.01, round(mid * 5e-7, 2))
    bid = max(0.01, round(mid - half_spread, 2))
    ask = max(bid + 0.01, round(mid + half_spread, 2))
    return QuoteTick(
        instrument_id=inst_id,
        bid_price=Price(bid, 2),
        ask_price=Price(ask, 2),
        bid_size=Quantity(2.5, 4),
        ask_size=Quantity(2.5, 4),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def _poly_quote(
    inst_id: InstrumentId,
    bid: float,
    ask: float,
    ts_ns: int,
    size: float = 1500.0,
    *,
    bid_size: float | None = None,
    ask_size: float | None = None,
) -> QuoteTick:
    b = max(0.01, min(0.98, round_down_tick(bid, 0.01)))
    a = max(round(b + 0.01, 2), min(0.99, round_down_tick(ask, 0.01)))
    if a <= b:
        a = min(0.99, round(b + 0.01, 2))
        b = max(0.01, round(a - 0.01, 2))
    eff_bid_sz = max(0.01, float(bid_size) if bid_size is not None and bid_size > 0.0 else size)
    eff_ask_sz = max(0.01, float(ask_size) if ask_size is not None and ask_size > 0.0 else size)
    return QuoteTick(
        instrument_id=inst_id,
        bid_price=Price(b, 2),
        ask_price=Price(a, 2),
        bid_size=Quantity(eff_bid_sz, 2),
        ask_size=Quantity(eff_ask_sz, 2),
        ts_event=ts_ns,
        ts_init=ts_ns,
    )


def _book_from_fair(
    p_up: float,
    *,
    spread: float = 0.02,
    up_ask_dip: float = 0.0,
    dn_ask_dip: float = 0.0,
    bid_discount: float = 0.03,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Derive realistic Up/Down L1 quotes from fair probability with optional retail ask dips."""
    p_dn = 1.0 - p_up

    up_bid = max(0.01, min(0.97, round_down_tick(p_up - bid_discount, 0.01)))
    up_ask = max(round(up_bid + 0.01, 2), min(0.99, round(up_bid + spread, 2)))
    if up_ask_dip > 0.0:
        up_ask = max(0.02, round(up_ask - up_ask_dip, 2))
        up_bid = max(0.01, min(up_bid, round(up_ask - 0.01, 2)))

    dn_bid = max(0.01, min(0.97, round_down_tick(p_dn - bid_discount, 0.01)))
    dn_ask = max(round(dn_bid + 0.01, 2), min(0.99, round(dn_bid + spread, 2)))
    if dn_ask_dip > 0.0:
        dn_ask = max(0.02, round(dn_ask - dn_ask_dip, 2))
        dn_bid = max(0.01, min(dn_bid, round(dn_ask - 0.01, 2)))

    return (up_bid, up_ask), (dn_bid, dn_ask)


# ----------------------------------------------------------------------
# Multi-Regime Market Generator & Historical Spot Loader
# ----------------------------------------------------------------------


def _build_clean_trend_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Clean directional drift with uninformed retail dips and late-window TP_LOCK."""
    direction = 1.0 if window_idx % 2 == 0 else -1.0
    ticks: list[QuoteTick] = []
    spot = spot_open

    # Deterministic step interval (2s for 5m keeps 64+ engine runs crisp & realistic)
    step_sec = max(2, duration_sec // 150)
    target_final_bps = rng.uniform(48.0, 65.0)
    drift_per_step_bps = target_final_bps / max(1, duration_sec // step_sec)

    # Emit opening anchor at t=0
    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    prev_up = (0.49, 0.51)
    prev_dn = (0.49, 0.51)
    last_dip_sec = -999

    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        frac = sec / duration_sec
        # Smooth early ramp into favorite zone, steady continuation afterward
        if frac < 0.08:
            step_bps = direction * (drift_per_step_bps * 2.2) + rng.gauss(0.0, 0.6)
        else:
            step_bps = direction * drift_per_step_bps + rng.gauss(0.0, 0.8)
        spot = max(0.01, spot * (1.0 + step_bps / 10_000.0))

        tau_sec = max(0.0, float(duration_sec - sec))
        p_up = binary_fair_prob_up(spot, spot_open, tau_sec, sigma_1s)
        fav_is_up = direction > 0.0
        p_fav = p_up if fav_is_up else (1.0 - p_up)

        # Normal calm quote first so post-only orders rest cleanly before retail dips
        up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.03)
        ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))

        # Calm heartbeat at +150ms ensures inflight post-only bids are accepted cleanly
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

        # Periodic uninformed retail flow crossing our favorite maker bid (no spot shock!)
        if (
            0.06 <= frac <= 0.48
            and 0.58 <= p_fav <= 0.84
            and (sec - last_dip_sec) >= max(8, duration_sec // 36)
        ):
            last_dip_sec = sec
            dip_t = t_ns + 450 * NS_PER_MS
            if fav_is_up:
                dip_ask = max(0.02, round(up_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(up_inst.id, dip_bid, dip_ask, dip_t))
            else:
                dip_ask = max(0.02, round(dn_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(dn_inst.id, dip_bid, dip_ask, dip_t))

        # Late-window opposite side drops <= 0.14 -> retail dip fills our TP_LOCK maker bid!
        p_opp = 1.0 - p_fav
        if 0.55 <= frac <= 0.88 and 0.04 <= p_opp <= 0.14 and (sec % max(10, step_sec * 5) == 0):
            tp_t = t_ns + 450 * NS_PER_MS
            if fav_is_up:
                # Opposite is Down; bid peg is dn_pair[0], ask touches dn_pair[0]
                tp_ask = max(0.02, round(dn_pair[0], 2))
                tp_bid = max(0.01, round(tp_ask - 0.01, 2))
                ticks.append(_poly_quote(dn_inst.id, tp_bid, tp_ask, tp_t))
            else:
                tp_ask = max(0.02, round(up_pair[0], 2))
                tp_bid = max(0.01, round(tp_ask - 0.01, 2))
                ticks.append(_poly_quote(up_inst.id, tp_bid, tp_ask, tp_t))

        prev_up, prev_dn = up_pair, dn_pair

    _ = (prev_up, prev_dn)
    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime=MarketRegime.CLEAN_TREND.value,
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_single_reversal_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Mid-window V-reversal testing Soft/Hard SL, Pyramid Guard, and MaxFlips=1."""
    direction = 1.0 if window_idx % 2 == 0 else -1.0
    ticks: list[QuoteTick] = []
    step_sec = max(2, duration_sec // 150)

    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    spot = spot_open
    peak_bps = rng.uniform(30.0, 38.0)
    rev_bps = rng.uniform(36.0, 46.0)
    last_dip_sec = -999

    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        frac = sec / duration_sec

        # Piecewise trajectory:
        # 0.00-0.28: ramp cleanly to +peak_bps (favorite climbs 0.62 -> 0.80)
        # 0.28-0.55: sharp V-reversal down to -rev_bps (triggers Soft/Hard SL -> flip #1)
        # 0.55-0.75: stays at -rev_bps (if unlimited flips, re-enters on opposite side!)
        # 0.75-1.00: secondary late reversal back toward +12bp (punishes unlimited-flip re-entry!)
        if frac < 0.28:
            target_bps = direction * peak_bps * (frac / 0.28)
        elif frac < 0.55:
            u = (frac - 0.28) / 0.27
            target_bps = direction * (peak_bps * (1.0 - u) - rev_bps * u)
        elif frac < 0.75:
            target_bps = -direction * rev_bps
        else:
            u = (frac - 0.75) / 0.25
            target_bps = -direction * rev_bps * (1.0 - u) + direction * 18.0 * u

        noise_bps = rng.gauss(0.0, 0.5)
        spot = max(0.01, spot_open * (1.0 + (target_bps + noise_bps) / 10_000.0))

        tau_sec = max(0.0, float(duration_sec - sec))
        p_up = binary_fair_prob_up(spot, spot_open, tau_sec, sigma_1s)
        up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.02)

        ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

        # Retail fills during leg 1 (initial build + pyramid temptation) and leg 3 (re-entry trap)
        if (0.07 <= frac <= 0.26 or 0.57 <= frac <= 0.72) and (sec - last_dip_sec) >= 12:
            last_dip_sec = sec
            dip_t = t_ns + 450 * NS_PER_MS
            fav_up = p_up >= 0.5
            if fav_up:
                dip_ask = max(0.02, round(up_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(up_inst.id, dip_bid, dip_ask, dip_t))
            else:
                dip_ask = max(0.02, round(dn_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(dn_inst.id, dip_bid, dip_ask, dip_t))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime=MarketRegime.SINGLE_REVERSAL.value,
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_multi_flip_whipsaw_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Repeated high-amplitude crosses around spot_open testing Chop & MaxFlips guards."""
    phase_sign = 1.0 if window_idx % 2 == 0 else -1.0
    ticks: list[QuoteTick] = []
    step_sec = max(2, duration_sec // 150)

    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    spot = spot_open
    amplitude_bps = rng.uniform(26.0, 34.0)
    n_half_cycles = 6
    last_dip_sec = -999

    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        frac = sec / duration_sec
        # Sinusoidal whipsaw crossing spot_open 5 times across the window
        wave = math.sin(frac * math.pi * n_half_cycles)
        target_bps = phase_sign * amplitude_bps * wave + rng.gauss(0.0, 0.7)
        spot = max(0.01, spot_open * (1.0 + target_bps / 10_000.0))

        tau_sec = max(0.0, float(duration_sec - sec))
        p_up = binary_fair_prob_up(spot, spot_open, tau_sec, sigma_1s)
        up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.02)

        ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))
        ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
        ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

        # Near every swing peak, retail sellers fill resting favorite bids right before the turn
        if abs(wave) >= 0.75 and (sec - last_dip_sec) >= 10:
            last_dip_sec = sec
            dip_t = t_ns + 450 * NS_PER_MS
            if p_up >= 0.5:
                dip_ask = max(0.02, round(up_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(up_inst.id, dip_bid, dip_ask, dip_t))
            else:
                dip_ask = max(0.02, round(dn_pair[0], 2))
                dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                ticks.append(_poly_quote(dn_inst.id, dip_bid, dip_ask, dip_t))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime=MarketRegime.MULTI_FLIP_WHIPSAW.value,
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_toxic_spot_shock_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Sudden 12-18bp 500ms Binance spot shocks swept 200-350ms later on Polymarket.

    Directly tests Cancel-on-Move detection and cancel RTT (<50ms vs 2000ms):
    1. Calm setup in direction ``d`` so strategy posts a resting favorite BUILD bid.
    2. Sudden 12-18bp adverse impulse on Binance at ``t_shock``:
       - Fast Cancel-on-Move (50ms) cancels BEFORE the +220..350ms toxic sweep!
       - Slow cancel (2000ms) or disabled Cancel-on-Move gets swept at the stale high bid!
    3. Follow-through cascade drives spot across ``spot_open`` so the stale toxic fill loses!
    """
    direction = 1.0 if window_idx % 2 == 0 else -1.0
    ticks: list[QuoteTick] = []
    step_sec = max(2, duration_sec // 150)

    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    shock_sec = int(duration_sec * 0.20)
    shock_sec = shock_sec - (shock_sec % step_sec)
    shock_bps = rng.uniform(12.0, 17.0)
    sweep_delay_ms = rng.randint(200, 350)

    # Pre-shock level: strong enough that p_fav ~ 0.78 -> resting bid at ~0.68
    # After 12-17bp impulse leg, p_fav drops to ~0.70 (fair_cap still ~0.68 -> lazy requote
    # does NOT cancel if cancel_on_move_enabled=False!), then toxic sweep crashes ask to 0.52
    # and follow-through drives spot to -38bp!
    setup_bps = 28.0
    post_shock_bps = setup_bps - shock_bps
    cascade_final_bps = -rng.uniform(35.0, 48.0)

    spot = spot_open
    stale_up_pair = (0.49, 0.51)
    stale_dn_pair = (0.49, 0.51)

    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        tau_sec = max(0.0, float(duration_sec - sec))

        if sec < shock_sec:
            # Calm build-up in direction `d` (no retail fills before the toxic shock!)
            ramp = min(1.0, sec / max(1.0, shock_sec * 0.45))
            bps = direction * setup_bps * ramp + rng.gauss(0.0, 0.3)
            spot = max(0.01, spot_open * (1.0 + bps / 10_000.0))
            p_up = binary_fair_prob_up(spot, spot_open, tau_sec, sigma_1s)
            # Wider bid discount (0.06) so resting bid sits below fair_cap even after initial 14bp
            # impulse when Cancel-on-Move is disabled — isolating the velocity shock guard!
            up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.06)

            ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))
            stale_up_pair, stale_dn_pair = up_pair, dn_pair

        elif sec == shock_sec:
            # 0. t_shock - 400ms: pre-shock spot anchor so 500ms SpotShockMonitor window is warm
            ticks.append(_spot_quote(spot_inst.id, spot, t_ns - 400 * NS_PER_MS))

            # 1. t_shock + 0ms: sudden 12-17bp adverse Binance spot shock!
            spot = max(0.01, spot_open * (1.0 + direction * post_shock_bps / 10_000.0))
            ticks.append(_spot_quote(spot_inst.id, spot, t_ns))

            # 2. t_shock + 100ms: Polymarket book is STILL stale at pre-shock quote
            # (allows fast 50ms Cancel-on-Move to cancel cleanly before toxic sweep!)
            ticks.append(
                _poly_quote(up_inst.id, stale_up_pair[0], stale_up_pair[1], t_ns + 100 * NS_PER_MS)
            )
            ticks.append(
                _poly_quote(dn_inst.id, stale_dn_pair[0], stale_dn_pair[1], t_ns + 105 * NS_PER_MS)
            )

            # 3. t_shock + 200..350ms: fast toxic taker sweeps stale Polymarket bids!
            sweep_t = t_ns + sweep_delay_ms * NS_PER_MS
            if direction > 0.0:
                swept_ask = max(0.35, round(stale_up_pair[0] - 0.14, 2))
                swept_bid = max(0.33, round(swept_ask - 0.02, 2))
                ticks.append(_poly_quote(up_inst.id, swept_bid, swept_ask, sweep_t))
                ticks.append(
                    _poly_quote(
                        dn_inst.id,
                        round(1.0 - swept_ask - 0.02, 2),
                        round(1.0 - swept_ask, 2),
                        sweep_t + 5 * NS_PER_MS,
                    )
                )
            else:
                swept_ask = max(0.35, round(stale_dn_pair[0] - 0.14, 2))
                swept_bid = max(0.33, round(swept_ask - 0.02, 2))
                ticks.append(_poly_quote(dn_inst.id, swept_bid, swept_ask, sweep_t))
                ticks.append(
                    _poly_quote(
                        up_inst.id,
                        round(1.0 - swept_ask - 0.02, 2),
                        round(1.0 - swept_ask, 2),
                        sweep_t + 5 * NS_PER_MS,
                    )
                )

            # 4. t_shock + 600ms: immediate follow-through drop in spot across spot_open
            spot = max(0.01, spot_open * (1.0 + direction * (-8.0) / 10_000.0))
            ticks.append(_spot_quote(spot_inst.id, spot, t_ns + 600 * NS_PER_MS))

        else:
            # Post-shock cascade: spot dumps across spot_open and finishes strongly opposite!
            u = min(1.0, (sec - shock_sec) / max(1.0, duration_sec * 0.35))
            bps = direction * (-8.0 * (1.0 - u) + cascade_final_bps * u) + rng.gauss(0.0, 0.5)
            spot = max(0.01, spot_open * (1.0 + bps / 10_000.0))
            p_up = binary_fair_prob_up(spot, spot_open, tau_sec, sigma_1s)
            up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.02)

            ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime=MarketRegime.TOXIC_SPOT_SHOCK.value,
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def generate_multi_regime_windows(
    n_windows: int = 24,
    seed: int = 42,
    interval_mins: int = 5,
    symbol: str = "BTC",
    default_sigma_1m_bps: float = 22.0,
) -> list[MarketWindow]:
    """Generate deterministic multi-regime Binance + Polymarket windows.

    Cycles evenly across all 4 regimes:
    1. ``clean_trend``
    2. ``single_reversal``
    3. ``multi_flip_whipsaw``
    4. ``toxic_spot_shock``
    """
    if n_windows <= 0:
        return []

    rng = random.Random(seed)
    duration_sec = interval_mins * 60
    sigma_1s = (default_sigma_1m_bps / 10_000.0) / math.sqrt(60.0)
    spot_inst = _make_spot_instrument(symbol)

    windows: list[MarketWindow] = []
    clean = symbol.strip().upper().removesuffix("USDT")
    spot_anchor = _DEFAULT_SYNTHETIC_ANCHOR.get(clean, 1_000.0)

    for idx in range(n_windows):
        regime = _SYNTHETIC_REGIMES[idx % len(_SYNTHETIC_REGIMES)]
        start_sec = BASE_EPOCH_SEC + idx * duration_sec
        start_ns = start_sec * NS_PER_SEC
        end_ns = (start_sec + duration_sec) * NS_PER_SEC
        cond_id = f"0xsim{seed:04d}{idx:04d}"

        up_inst = _make_binary_option(
            cond_id, "up", "Up", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )
        dn_inst = _make_binary_option(
            cond_id, "dn", "Down", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )

        win_rng = random.Random(seed * 10_003 + idx * 97)
        spot_open = round(spot_anchor + spot_anchor * win_rng.uniform(-0.004, 0.004), 2)

        if regime == MarketRegime.CLEAN_TREND:
            win = _build_clean_trend_window(
                idx,
                start_ns,
                duration_sec,
                spot_open,
                spot_inst,
                up_inst,
                dn_inst,
                win_rng,
                sigma_1s,
            )
        elif regime == MarketRegime.SINGLE_REVERSAL:
            win = _build_single_reversal_window(
                idx,
                start_ns,
                duration_sec,
                spot_open,
                spot_inst,
                up_inst,
                dn_inst,
                win_rng,
                sigma_1s,
            )
        elif regime == MarketRegime.MULTI_FLIP_WHIPSAW:
            win = _build_multi_flip_whipsaw_window(
                idx,
                start_ns,
                duration_sec,
                spot_open,
                spot_inst,
                up_inst,
                dn_inst,
                win_rng,
                sigma_1s,
            )
        else:
            win = _build_toxic_spot_shock_window(
                idx,
                start_ns,
                duration_sec,
                spot_open,
                spot_inst,
                up_inst,
                dn_inst,
                win_rng,
                sigma_1s,
            )

        windows.append(win)
        spot_anchor = win.spot_close

    _ = rng
    return windows


def _parse_spot_bars(raw: Any) -> list[tuple[int, float]]:
    """Parse Binance 1s JSON bars ``{ts: [o, h, l, c, v]}`` into sorted ``(ts_sec, close)``."""
    bars: list[tuple[int, float]] = []
    if isinstance(raw, dict):
        if "bars" in raw and isinstance(raw["bars"], (dict, list)):
            return _parse_spot_bars(raw["bars"])
        for k, v in raw.items():
            ts_int = int(float(k))
            if ts_int > 10_000_000_000:
                ts_int //= 1000
            if isinstance(v, (list, tuple)) and len(v) >= 4:
                close_px = float(v[3])
            elif isinstance(v, dict) and "c" in v:
                close_px = float(v["c"])
            elif isinstance(v, (int, float)):
                close_px = float(v)
            else:
                continue
            if close_px > 0.0:
                bars.append((ts_int, close_px))
    elif isinstance(raw, list):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) >= 5:
                ts_int = int(float(item[0]))
                if ts_int > 10_000_000_000:
                    ts_int //= 1000
                close_px = float(item[4])
                if close_px > 0.0:
                    bars.append((ts_int, close_px))
    bars.sort(key=lambda pair: pair[0])
    return bars


def load_spot_file_windows(
    spot_file: str | Path,
    *,
    n_windows: int = 24,
    interval_mins: int = 5,
    seed: int = 42,
    symbol: str = "BTC",
    default_sigma_1m_bps: float = 22.0,
) -> list[MarketWindow]:
    """Load real Binance 1s JSON bars ``{ts: [o, h, l, c, v]}`` and synthesize Polymarket books."""
    raw = json.loads(Path(spot_file).read_text(encoding="utf-8"))
    bars = _parse_spot_bars(raw)
    if len(bars) < 2:
        raise ValueError(f"Spot file {spot_file} contains fewer than 2 valid 1s bars")

    duration_sec = interval_mins * 60
    sigma_1s = (default_sigma_1m_bps / 10_000.0) / math.sqrt(60.0)
    spot_inst = _make_spot_instrument(symbol)
    rng = random.Random(seed)

    # Group bars into contiguous interval_mins windows aligned to first timestamp
    t0 = bars[0][0]
    buckets: dict[int, list[tuple[int, float]]] = {}
    for ts_sec, close_px in bars:
        w_idx = (ts_sec - t0) // duration_sec
        if w_idx < 0:
            continue
        buckets.setdefault(w_idx, []).append((ts_sec, close_px))

    windows: list[MarketWindow] = []
    for out_idx, b_idx in enumerate(sorted(buckets.keys())):
        if len(windows) >= n_windows:
            break
        w_bars = buckets[b_idx]
        if len(w_bars) < 2:
            continue

        start_sec = t0 + b_idx * duration_sec
        end_sec = start_sec + duration_sec
        start_ns = start_sec * NS_PER_SEC
        end_ns = end_sec * NS_PER_SEC
        cond_id = f"0xhist{out_idx:04d}"

        up_inst = _make_binary_option(
            cond_id, "up", "Up", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )
        dn_inst = _make_binary_option(
            cond_id, "dn", "Down", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )

        spot_open = w_bars[0][1]
        spot_close = w_bars[-1][1]
        ticks: list[QuoteTick] = []
        prev_px = spot_open
        prev_up = (0.49, 0.51)
        prev_dn = (0.49, 0.51)

        for i, (ts_sec, px) in enumerate(w_bars):
            t_ns = ts_sec * NS_PER_SEC
            tau_sec = max(0.0, float(end_sec - ts_sec))
            p_up = binary_fair_prob_up(px, spot_open, tau_sec, sigma_1s)
            up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.02)
            ret_bps = abs((px - prev_px) / prev_px) * 10_000.0 if prev_px > 0.0 else 0.0

            ticks.append(_spot_quote(spot_inst.id, px, t_ns))
            if ret_bps >= 6.0 and i > 0:
                # Model realistic 250ms Polymarket book reaction lag on sharp spot moves
                ticks.append(
                    _poly_quote(up_inst.id, prev_up[0], prev_up[1], t_ns + 100 * NS_PER_MS)
                )
                ticks.append(
                    _poly_quote(dn_inst.id, prev_dn[0], prev_dn[1], t_ns + 105 * NS_PER_MS)
                )
                sweep_delay = rng.randint(200, 350)
                ticks.append(
                    _poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + sweep_delay * NS_PER_MS)
                )
                ticks.append(
                    _poly_quote(
                        dn_inst.id, dn_pair[0], dn_pair[1], t_ns + (sweep_delay + 5) * NS_PER_MS
                    )
                )
            else:
                ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 10 * NS_PER_MS))
                ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 20 * NS_PER_MS))
                ticks.append(
                    _poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS)
                )
                ticks.append(
                    _poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS)
                )
                # Occasional uninformed retail dip
                if i > 10 and i % 15 == 0 and 0.58 <= max(p_up, 1.0 - p_up) <= 0.88:
                    dip_t = t_ns + 400 * NS_PER_MS
                    if p_up >= 0.5:
                        dip_ask = max(0.02, round(up_pair[0], 2))
                        dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                        ticks.append(_poly_quote(up_inst.id, dip_bid, dip_ask, dip_t))
                    else:
                        dip_ask = max(0.02, round(dn_pair[0], 2))
                        dip_bid = max(0.01, round(dip_ask - 0.01, 2))
                        ticks.append(_poly_quote(dn_inst.id, dip_bid, dip_ask, dip_t))

            prev_px = px
            prev_up, prev_dn = up_pair, dn_pair

        windows.append(
            MarketWindow(
                window_idx=out_idx,
                condition_id=cond_id,
                regime=MarketRegime.HISTORICAL_SPOT.value,
                start_ns=start_ns,
                end_ns=end_ns,
                spot_open=spot_open,
                spot_close=spot_close,
                spot_instrument=spot_inst,
                up_instrument=up_inst,
                down_instrument=dn_inst,
                ticks=ticks,
            )
        )

    if not windows:
        raise ValueError(f"No valid windows could be constructed from {spot_file}")
    return windows


def build_causal_seed_bars_from_1s(
    bars_1s: Sequence[tuple[int, float]],
    cutoff_ns: int,
    *,
    params: StrategyParams | None = None,
) -> dict[Timeframe, list[OHLCBar]]:
    """Build strictly closed ``1m/5m/15m/1h`` bars from 1s spot history ending at ``cutoff_ns``."""
    engine = (
        MultiTimeframeMAEngine.from_params(params)
        if params is not None
        else MultiTimeframeMAEngine()
    )
    for ts_sec, close_px in bars_1s:
        ts_ns = ts_sec * NS_PER_SEC
        if ts_ns >= cutoff_ns:
            break
        engine.on_spot_tick(close_px, ts_ns)

    out: dict[Timeframe, list[OHLCBar]] = {}
    for tf in ALL_TIMEFRAMES:
        tf_state = engine._tf_states[tf]
        bars = [b for b in tf_state.closed_bars if b.close_ns <= cutoff_ns]
        live = tf_state.live_bar
        if live is not None and live.close_ns <= cutoff_ns:
            bars.append(
                OHLCBar(
                    open_ns=live.open_ns,
                    close_ns=live.close_ns,
                    open=live.open,
                    high=live.high,
                    low=live.low,
                    close=live.close,
                )
            )
        out[tf] = bars
    return out


def build_synthetic_sniper_seed_bars(
    cutoff_ns: int,
    end_spot: float,
    *,
    seed: int = 42,
    default_sigma_1m_bps: float = 22.0,
    max_bars: int = 300,
    trend_bps_per_hour: float = 18.0,
) -> dict[Timeframe, list[OHLCBar]]:
    """Build deterministic, strictly causal pre-window 1m/5m/15m/1h bars ending at ``cutoff_ns``.

    Generates 26 hours of aligned 1m bars aggregated into 5m, 15m, and 1h closed bars so all
    multi-timeframe EMA9/EMA21 and ATR indicators are warmed up on window 0 without lookahead.
    """
    if end_spot <= 0.0:
        end_spot = 100_000.0
    rng = random.Random(seed ^ 0x51F3E7)
    ns_1m = 60 * NS_PER_SEC
    end_1m_ns = (cutoff_ns // ns_1m) * ns_1m
    n_1m = 26 * 60  # 26 hours -> 26 1h bars, 104 15m bars, 312 5m bars, 1560 1m bars

    drift_1m = (trend_bps_per_hour / 60.0) / 10_000.0
    vol_1m = (max(5.0, default_sigma_1m_bps) / 10_000.0) * 0.40

    raw_closes: list[float] = [1.0]
    px = 1.0
    for _ in range(n_1m):
        ret = drift_1m + rng.gauss(0.0, vol_1m)
        px = max(0.05, px * (1.0 + ret))
        raw_closes.append(px)

    scale = end_spot / raw_closes[-1]
    scaled = [c * scale for c in raw_closes]

    bars_1m: list[OHLCBar] = []
    wick_frac = max(2.0, default_sigma_1m_bps) / 10_000.0 * 0.35
    for idx in range(n_1m):
        open_ns = end_1m_ns - (n_1m - idx) * ns_1m
        close_ns = open_ns + ns_1m
        if close_ns > cutoff_ns:
            continue
        o_px = scaled[idx]
        c_px = scaled[idx + 1]
        hi = max(o_px, c_px) * (1.0 + abs(rng.gauss(0.0, wick_frac)))
        lo = max(0.01, min(o_px, c_px) * (1.0 - abs(rng.gauss(0.0, wick_frac))))
        bars_1m.append(
            OHLCBar(
                open_ns=open_ns,
                close_ns=close_ns,
                open=round(o_px, 2),
                high=round(hi, 2),
                low=round(lo, 2),
                close=round(c_px, 2),
            )
        )

    def _aggregate(tf_sec: int) -> list[OHLCBar]:
        tf_ns = tf_sec * NS_PER_SEC
        buckets: dict[int, list[OHLCBar]] = {}
        for bar in bars_1m:
            b_open = (bar.open_ns // tf_ns) * tf_ns
            buckets.setdefault(b_open, []).append(bar)
        agg: list[OHLCBar] = []
        for b_open in sorted(buckets):
            b_close = b_open + tf_ns
            if b_close > cutoff_ns:
                continue
            grp = buckets[b_open]
            agg.append(
                OHLCBar(
                    open_ns=b_open,
                    close_ns=b_close,
                    open=grp[0].open,
                    high=max(b.high for b in grp),
                    low=min(b.low for b in grp),
                    close=grp[-1].close,
                )
            )
        return agg[-max_bars:]

    return {
        "1m": bars_1m[-max_bars:],
        "5m": _aggregate(300),
        "15m": _aggregate(900),
        "1h": _aggregate(3_600),
    }


def _build_sniper_trend_dip_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Bullish macro continuation with a calm intraday 1m/5m dip and lagging CLOB panic."""
    ticks: list[QuoteTick] = []
    spot = spot_open
    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    dip_start = int(duration_sec * 0.25)
    dip_bottom = int(duration_sec * 0.34)
    dip_end = int(duration_sec * 0.46)
    step_sec = 5 if duration_sec <= 1_200 else 15
    book_sigma_1s = sigma_1s * 0.80

    sec = 0
    while sec < duration_sec:
        dt = 2 if (duration_sec - sec) <= 90 else step_sec
        sec = min(duration_sec, sec + dt)
        t_ns = start_ns + sec * NS_PER_SEC
        tau_sec = max(0.0, float(duration_sec - sec))

        if sec < dip_start:
            # Build bullish lead above open (+30..+45 bps)
            step_bps = 1.4 + rng.gauss(0.0, 2.2)
        elif sec <= dip_bottom:
            # Gradual 1m/5m dip (-32 bps total, calm per-step -> no SpotShock)
            n_dip_steps = max(1, (dip_bottom - dip_start) // step_sec)
            step_bps = -(32.0 / n_dip_steps) + rng.gauss(0.0, 0.4)
        elif sec <= dip_end:
            # Recovery rally back into bullish trend
            n_rec_steps = max(1, (dip_end - dip_bottom) // step_sec)
            step_bps = (42.0 / n_rec_steps) + rng.gauss(0.0, 1.5)
        else:
            # Steady bullish continuation into settlement
            step_bps = 0.70 + rng.gauss(0.0, 2.0)

        spot = max(0.01, spot * (1.0 + step_bps / 10_000.0))
        p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
        ticks.append(_spot_quote(spot_inst.id, spot, t_ns))

        # During the dip bottom, Polymarket retail panics & underprices Up by 10 cents
        if dip_start + step_sec <= sec <= dip_bottom + 2 * step_sec:
            lag_p_up = max(0.15, p_up - 0.10)
            up_bid = max(0.02, min(0.95, round_down_tick(lag_p_up - 0.01, 0.01)))
            up_ask = min(0.99, round(up_bid + 0.02, 2))
            dn_bid = max(0.01, min(0.97, round_down_tick(1.0 - lag_p_up - 0.01, 0.01)))
            dn_ask = min(0.99, round(dn_bid + 0.02, 2))
            ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, t_ns + 150 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, t_ns + 160 * NS_PER_MS))
        else:
            up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.01)
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime="sniper_trend_dip",
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_sniper_settle_lag_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Clear late-window TWAP lock-in where Polymarket asks lag realized fair value by 5-7c."""
    ticks: list[QuoteTick] = []
    spot = spot_open
    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    step_sec = 5 if duration_sec <= 1_200 else 15
    settle_zone = 150 if duration_sec <= 1_200 else 260
    book_sigma_1s = sigma_1s * 0.80
    sec = 0
    while sec < duration_sec:
        dt = 2 if (duration_sec - sec) <= 90 else step_sec
        sec = min(duration_sec, sec + dt)
        t_ns = start_ns + sec * NS_PER_SEC
        tau_sec = max(0.0, float(duration_sec - sec))

        if tau_sec > settle_zone:
            step_bps = 0.40 + rng.gauss(0.0, 2.2)
        else:
            # Clean bullish acceleration into the 60s TWAP lock-in zone
            step_bps = 0.90 + rng.gauss(0.0, 1.2)

        spot = max(0.01, spot * (1.0 + step_bps / 10_000.0))
        p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
        ticks.append(_spot_quote(spot_inst.id, spot, t_ns))

        # Inside final settlement countdown, CLOB lags true TWAP-BS by 6 cents
        if 12.0 <= tau_sec <= 90.0 and p_up >= 0.82:
            lag_ask = max(0.60, min(0.90, round_down_tick(p_up - 0.06, 0.01)))
            lag_bid = max(0.58, round(lag_ask - 0.02, 2))
            dn_bid = max(0.01, min(0.40, round_down_tick(1.0 - lag_ask - 0.01, 0.01)))
            dn_ask = min(0.99, round(dn_bid + 0.02, 2))
            ticks.append(_poly_quote(up_inst.id, lag_bid, lag_ask, t_ns + 200 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, t_ns + 210 * NS_PER_MS))
        else:
            up_pair, dn_pair = _book_from_fair(p_up, spread=0.02, bid_discount=0.01)
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 150 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 160 * NS_PER_MS))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime="sniper_settle_lag",
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_sniper_chop_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Mean-reverting chop with efficient quotes (tests sniper discipline & zero overtrading)."""
    ticks: list[QuoteTick] = []
    spot = spot_open
    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    step_sec = 5 if duration_sec <= 1_200 else 15
    book_sigma_1s = sigma_1s * 0.80
    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        tau_sec = max(0.0, float(duration_sec - sec))
        wave_bps = 8.0 * math.sin(2.0 * math.pi * (sec / max(120.0, duration_sec / 4.0)))
        spot = max(0.01, spot_open * (1.0 + (wave_bps + rng.gauss(0.0, 3.0)) / 10_000.0))
        p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
        # Efficient zero-lag CLOB in chop (no artificial stale-book edge)
        up_bid = max(0.01, min(0.95, round_down_tick(p_up - 0.01, 0.01)))
        up_ask = min(0.99, round(up_bid + 0.04, 2))
        dn_bid = max(0.01, min(0.95, round_down_tick((1.0 - p_up) - 0.01, 0.01)))
        dn_ask = min(0.99, round(dn_bid + 0.04, 2))
        ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, t_ns))
        ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, t_ns))
        ticks.append(_spot_quote(spot_inst.id, spot, t_ns + 5 * NS_PER_MS))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime="sniper_chop_whipsaw",
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def _build_sniper_toxic_shock_window(
    window_idx: int,
    start_ns: int,
    duration_sec: int,
    spot_open: float,
    spot_inst: CurrencyPair,
    up_inst: BinaryOption,
    dn_inst: BinaryOption,
    rng: random.Random,
    sigma_1s: float,
) -> MarketWindow:
    """Sharp 500ms-1500ms flash crash reversal to verify SpotShock anti-knife defense."""
    ticks: list[QuoteTick] = []
    spot = spot_open
    ticks.append(_spot_quote(spot_inst.id, spot_open, start_ns))
    ticks.append(_poly_quote(up_inst.id, 0.49, 0.51, start_ns + 10 * NS_PER_MS))
    ticks.append(_poly_quote(dn_inst.id, 0.49, 0.51, start_ns + 20 * NS_PER_MS))

    shock_sec = int(duration_sec * 0.45)
    step_sec = 5 if duration_sec <= 1_200 else 15
    book_sigma_1s = sigma_1s * 0.80
    for sec in range(step_sec, duration_sec + 1, step_sec):
        t_ns = start_ns + sec * NS_PER_SEC
        tau_sec = max(0.0, float(duration_sec - sec))

        if sec < shock_sec:
            spot = max(0.01, spot * (1.0 + (0.20 + rng.gauss(0.0, 2.5)) / 10_000.0))
            p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
            ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
            up_bid = max(0.01, min(0.95, round_down_tick(p_up - 0.01, 0.01)))
            up_ask = min(0.99, round(up_bid + 0.04, 2))
            dn_bid = max(0.01, min(0.95, round_down_tick((1.0 - p_up) - 0.01, 0.01)))
            dn_ask = min(0.99, round(dn_bid + 0.04, 2))
            ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, t_ns + 20 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, t_ns + 30 * NS_PER_MS))
        elif sec == shock_sec:
            # Violent 1500ms flash crash (-42 bps through spot_open in 3 sub-second bursts!)
            stale_p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
            for ms_off, drop_bps in ((0, -14.0), (400, -14.0), (900, -14.0)):
                spot = max(0.01, spot * (1.0 + drop_bps / 10_000.0))
                ticks.append(_spot_quote(spot_inst.id, spot, t_ns + ms_off * NS_PER_MS))
            # Toxic lagging Polymarket quotes right during the shock
            up_pair, dn_pair = _book_from_fair(
                max(0.15, stale_p_up - 0.12), spread=0.02, bid_discount=0.01
            )
            ticks.append(_poly_quote(up_inst.id, up_pair[0], up_pair[1], t_ns + 1000 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_pair[0], dn_pair[1], t_ns + 1010 * NS_PER_MS))
        else:
            spot = max(0.01, spot * (1.0 + (-0.25 + rng.gauss(0.0, 2.5)) / 10_000.0))
            p_up = binary_fair_prob_up(spot, spot_open, max(tau_sec, 1.0), book_sigma_1s)
            ticks.append(_spot_quote(spot_inst.id, spot, t_ns))
            up_bid = max(0.01, min(0.95, round_down_tick(p_up - 0.01, 0.01)))
            up_ask = min(0.99, round(up_bid + 0.04, 2))
            dn_bid = max(0.01, min(0.95, round_down_tick((1.0 - p_up) - 0.01, 0.01)))
            dn_ask = min(0.99, round(dn_bid + 0.04, 2))
            ticks.append(_poly_quote(up_inst.id, up_bid, up_ask, t_ns + 20 * NS_PER_MS))
            ticks.append(_poly_quote(dn_inst.id, dn_bid, dn_ask, t_ns + 30 * NS_PER_MS))

    return MarketWindow(
        window_idx=window_idx,
        condition_id=up_inst.info["condition_id"],
        regime="sniper_toxic_shock",
        start_ns=start_ns,
        end_ns=start_ns + duration_sec * NS_PER_SEC,
        spot_open=spot_open,
        spot_close=spot,
        spot_instrument=spot_inst,
        up_instrument=up_inst,
        down_instrument=dn_inst,
        ticks=ticks,
    )


def generate_sniper_benchmark_windows(
    n_windows: int = 12,
    seed: int = 42,
    interval_mins: int = 15,
    symbol: str = "BTC",
    default_sigma_1m_bps: float = 22.0,
) -> list[MarketWindow]:
    """Generate deterministic BTC 15m/1h benchmark windows tailored for ``mtf_sniper``.

    Cycles across four realistic regimes without modifying ``generate_multi_regime_windows``:
    1. ``sniper_trend_dip``: macro trend + calm intraday 1m/5m dip + lagging panic CLOB quotes
    2. ``sniper_settle_lag``: final settlement-countdown 60s TWAP lock-in lag
    3. ``sniper_chop_whipsaw``: efficient mean-reverting chop (tests non-overtrading)
    4. ``sniper_toxic_shock``: sharp 500ms-1500ms flash crash reversal (tests SpotShock defense)
    """
    if n_windows <= 0:
        return []

    duration_sec = interval_mins * 60
    sigma_1s = (default_sigma_1m_bps / 10_000.0) / math.sqrt(60.0)
    spot_inst = _make_spot_instrument(symbol)
    clean = symbol.strip().upper().removesuffix("USDT")
    spot_anchor = _DEFAULT_SYNTHETIC_ANCHOR.get(clean, 1_000.0)

    builders = (
        _build_sniper_trend_dip_window,
        _build_sniper_settle_lag_window,
        _build_sniper_chop_window,
        _build_sniper_toxic_shock_window,
    )
    windows: list[MarketWindow] = []
    for idx in range(n_windows):
        start_sec = BASE_EPOCH_SEC + idx * duration_sec
        start_ns = start_sec * NS_PER_SEC
        end_ns = (start_sec + duration_sec) * NS_PER_SEC
        cond_id = f"0xsnp{seed:04d}{idx:04d}"

        up_inst = _make_binary_option(
            cond_id, "up", "Up", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )
        dn_inst = _make_binary_option(
            cond_id, "dn", "Down", start_ns, end_ns, symbol=symbol, interval_mins=interval_mins
        )
        win_rng = random.Random(seed * 20_011 + idx * 131)
        builder = builders[idx % len(builders)]
        win = builder(
            idx,
            start_ns,
            duration_sec,
            round(spot_anchor, 2),
            spot_inst,
            up_inst,
            dn_inst,
            win_rng,
            sigma_1s,
        )
        windows.append(win)
        spot_anchor = win.spot_close

    return windows


# ----------------------------------------------------------------------
# Single-Window NautilusTrader 2.0 BacktestEngine Runner
# ----------------------------------------------------------------------


def _run_window(
    window: MarketWindow,
    params: StrategyParams,
    *,
    cancel_latency_ms: int,
    base_latency_ms: int,
    insert_latency_ms: int = 0,
    update_latency_ms: int = 0,
    fill_model: Any | None = None,
    liquidity_consumption: bool = False,
    use_polymarket_fee_model: bool = False,
    ma_engine: MultiTimeframeMAEngine | None = None,
    har_mr_tracker: Any | None = None,
    bankroll_equity_usdc: float | None = None,
    bankroll_peak_equity_usdc: float | None = None,
) -> WindowBacktestResult:
    """Execute one binary market window inside a genuine NautilusTrader 2.0 BacktestEngine."""
    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")

    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId(f"MM-BT-{window.window_idx:03d}"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )

    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )

    fee_model: Any = (
        PolymarketFeeModel()
        if use_polymarket_fee_model
        else ProbabilityPriceFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal(str(params.taker_fee_theta)),
        )
    )
    latency_model = StaticLatencyModel(
        base_latency_nanos=max(0, base_latency_ms) * NS_PER_MS,
        insert_latency_nanos=max(0, insert_latency_ms) * NS_PER_MS,
        update_latency_nanos=max(0, update_latency_ms) * NS_PER_MS,
        cancel_latency_nanos=max(0, cancel_latency_ms) * NS_PER_MS,
    )
    max_cap = (
        max(params.max_net_shares, params.dynamic_max_net_shares_cap)
        if params.dynamic_sizing_enabled
        else params.max_net_shares
    )
    starting_usdc = max(50_000.0, max_cap * 20.0)
    venue_kwargs: dict[str, Any] = {
        "venue": POLYMARKET_VENUE,
        "oms_type": OmsType.NETTING,
        "account_type": AccountType.CASH,
        "starting_balances": [Money(starting_usdc, usdc)],
        "fee_model": fee_model,
        "latency_model": latency_model,
        "book_type": BookType.L1_MBP,
        "liquidity_consumption": bool(liquidity_consumption),
    }
    if fill_model is not None:
        venue_kwargs["fill_model"] = fill_model
    engine.add_venue(**venue_kwargs)

    engine.add_instrument(window.spot_instrument)
    engine.add_instrument(window.up_instrument)
    engine.add_instrument(window.down_instrument)

    strategy_ref: list[BuyOnlyFavoriteMMStrategy] = []

    def _on_merge(cid: str, shares: float) -> None:
        if strategy_ref:
            strategy_ref[0].confirm_merge(cid, shares)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=window.spot_instrument.id,
        up_instrument_id=window.up_instrument.id,
        down_instrument_id=window.down_instrument.id,
        condition_id=window.condition_id,
        window_start_ns=window.start_ns,
        window_end_ns=window.end_ns,
        params=params,
        merge_callback=_on_merge,
        ma_engine=ma_engine,
        har_mr_tracker=har_mr_tracker,
        initial_equity_usdc=bankroll_equity_usdc,
        initial_peak_equity_usdc=bankroll_peak_equity_usdc,
        strategy_id=StrategyId(f"POLY-MM-{window.window_idx:03d}"),
    )
    if params.strategy_type == "convex_ask495":
        from poly_mm.strategies.convex_reversal.ask495 import ConvexAsk495Strategy

        strategy = ConvexAsk495Strategy(cfg)
    elif params.strategy_type == "apex_alpha":
        from poly_mm.strategies.apex_alpha.strategy import ApexAlphaStrategy

        strategy = ApexAlphaStrategy(cfg)
    elif params.strategy_type == "multi_horizon_15m":
        from poly_mm.strategies.multi_horizon_15m.strategy import MultiHorizon15mStrategy

        strategy = MultiHorizon15mStrategy(cfg)
    else:
        strategy = BuyOnlyFavoriteMMStrategy(cfg)
    strategy_ref.append(strategy)
    engine.add_strategy(strategy)

    engine.add_data(window.ticks, sort=True)
    engine.run()

    # Verify strictly ZERO SELL orders submitted
    orders = engine.cache.orders()
    sell_orders = sum(1 for o in orders if o.side == OrderSide.SELL)
    assert sell_orders == 0, (
        f"Buy-Only invariant violated in window {window.condition_id}: "
        f"{sell_orders} SELL order(s) submitted"
    )

    # Exact cost & bought share accounting directly from filled orders in Nautilus cache
    up_bought = 0.0
    up_spent = 0.0
    dn_bought = 0.0
    dn_spent = 0.0
    for order in orders:
        qty = order.filled_qty.as_double()
        if qty <= 0.0:
            continue
        avg_px = float(order.avg_px) if order.avg_px is not None else order.price.as_double()
        if order.instrument_id == window.up_instrument.id:
            up_bought += qty
            up_spent += qty * avg_px
        elif order.instrument_id == window.down_instrument.id:
            dn_bought += qty
            dn_spent += qty * avg_px

    metrics = strategy.get_metrics()
    win_metrics = metrics["windows"].get(window.condition_id, {})
    merged_shares = float(win_metrics.get("merged_shares", 0.0))
    total_fees = float(win_metrics.get("total_fees", 0.0))

    # Settlement payout at window expiry
    winner, payout_up, payout_dn = _resolve_window_outcome(window)

    rem_up = max(0.0, up_bought - merged_shares)
    rem_dn = max(0.0, dn_bought - merged_shares)
    cash_recycled = merged_shares * 1.0
    settlement_payout = rem_up * payout_up + rem_dn * payout_dn
    total_cost = up_spent + dn_spent + total_fees
    net_pnl = (cash_recycled + settlement_payout) - total_cost

    eq_before = bankroll_equity_usdc if params.dynamic_sizing_enabled else None
    eq_after = (
        max(0.0, bankroll_equity_usdc + net_pnl)
        if (params.dynamic_sizing_enabled and bankroll_equity_usdc is not None)
        else None
    )
    eff_clip = (
        float(win_metrics["effective_clip_shares"])
        if (params.dynamic_sizing_enabled and "effective_clip_shares" in win_metrics)
        else None
    )
    eff_max_net = (
        float(win_metrics["effective_max_net_shares"])
        if (params.dynamic_sizing_enabled and "effective_max_net_shares" in win_metrics)
        else None
    )
    sizing_reason = (
        win_metrics.get("sizing_reason") if params.dynamic_sizing_enabled else None
    )

    result = WindowBacktestResult(
        window_idx=window.window_idx,
        condition_id=window.condition_id,
        regime=window.regime,
        spot_open=window.spot_open,
        spot_close=window.spot_close,
        winner=winner,
        orders_submitted=int(metrics["orders_submitted"]),
        sell_orders_submitted=sell_orders,
        maker_fills=int(metrics["maker_fills"]),
        taker_fills=int(metrics["taker_fills"]),
        up_bought_shares=up_bought,
        dn_bought_shares=dn_bought,
        merged_shares=merged_shares,
        cash_recycled=cash_recycled,
        total_cost=total_cost,
        total_fees=total_fees,
        settlement_payout=settlement_payout,
        net_pnl=net_pnl,
        flips=int(win_metrics.get("flips", 0)),
        cancels_by_reason=dict(metrics["cancels_by_reason"]),
        blocked_by_reason=dict(metrics["blocked_by_reason"]),
        equity_before=eq_before,
        equity_after=eq_after,
        eff_clip_shares=eff_clip,
        eff_max_net_shares=eff_max_net,
        sizing_reason=sizing_reason,
    )
    engine.dispose()
    return result


def _aggregate_summary(
    name: str,
    results: list[WindowBacktestResult],
    *,
    cancel_latency_ms: int,
    base_latency_ms: int,
) -> BacktestSummary:
    total_pnl = 0.0
    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    wins = 0
    losses = 0
    flat = 0
    orders_submitted = 0
    sell_orders = 0
    maker_fills = 0
    taker_fills = 0
    total_fees = 0.0
    merged_shares = 0.0
    cash_recycled = 0.0
    total_flips = 0
    cancels_by_reason: dict[str, int] = {}
    blocked_by_reason: dict[str, int] = {}
    regime_map: dict[str, RegimeStats] = {}

    for r in results:
        total_pnl += r.net_pnl
        cum_pnl += r.net_pnl
        peak_pnl = max(peak_pnl, cum_pnl)
        max_dd = max(max_dd, peak_pnl - cum_pnl)

        if r.net_pnl > 1e-6:
            wins += 1
        elif r.net_pnl < -1e-6:
            losses += 1
        else:
            flat += 1

        orders_submitted += r.orders_submitted
        sell_orders += r.sell_orders_submitted
        maker_fills += r.maker_fills
        taker_fills += r.taker_fills
        total_fees += r.total_fees
        merged_shares += r.merged_shares
        cash_recycled += r.cash_recycled
        total_flips += r.flips

        for reason, cnt in r.cancels_by_reason.items():
            cancels_by_reason[reason] = cancels_by_reason.get(reason, 0) + cnt
        for reason, cnt in r.blocked_by_reason.items():
            blocked_by_reason[reason] = blocked_by_reason.get(reason, 0) + cnt

        rs = regime_map.setdefault(r.regime, RegimeStats(regime=r.regime))
        rs.windows += 1
        rs.net_pnl += r.net_pnl
        rs.maker_fills += r.maker_fills
        rs.taker_fills += r.taker_fills
        rs.merged_shares += r.merged_shares
        if r.net_pnl > 1e-6:
            rs.wins += 1
        elif r.net_pnl < -1e-6:
            rs.losses += 1
        else:
            rs.flat += 1

    for rs in regime_map.values():
        rs.avg_pnl = rs.net_pnl / rs.windows if rs.windows > 0 else 0.0

    n = len(results)
    active_windows = wins + losses
    win_rate = wins / active_windows if active_windows > 0 else 0.0
    total_fills = maker_fills + taker_fills
    maker_ratio = maker_fills / total_fills if total_fills > 0 else 0.0

    return BacktestSummary(
        name=name,
        n_windows=n,
        cancel_latency_ms=cancel_latency_ms,
        base_latency_ms=base_latency_ms,
        total_pnl=total_pnl,
        avg_window_pnl=total_pnl / n if n > 0 else 0.0,
        max_drawdown=max_dd,
        win_rate=win_rate,
        winning_windows=wins,
        losing_windows=losses,
        flat_windows=flat,
        orders_submitted=orders_submitted,
        sell_orders_submitted=sell_orders,
        maker_fills=maker_fills,
        taker_fills=taker_fills,
        maker_ratio=maker_ratio,
        total_fees=total_fees,
        merged_shares=merged_shares,
        cash_recycled=cash_recycled,
        total_flips=total_flips,
        cancels_by_reason=cancels_by_reason,
        blocked_by_reason=blocked_by_reason,
        regime_breakdown=regime_map,
        windows=results,
    )


# ----------------------------------------------------------------------
# Public Entry Points
# ----------------------------------------------------------------------


def _run_on_windows(
    windows: list[MarketWindow],
    params: StrategyParams,
    *,
    name: str,
    cancel_latency_ms: int,
    base_latency_ms: int,
    use_polymarket_fee_model: bool = False,
    ma_seed_bars: dict[Timeframe, Sequence[OHLCBar]] | None = None,
    ma_engine: MultiTimeframeMAEngine | None = None,
    initial_bankroll_usdc: float | None = None,
) -> BacktestSummary:
    rolling_ma = ma_engine
    if params.needs_ma_engine and rolling_ma is None:
        rolling_ma = MultiTimeframeMAEngine.from_params(params)
        if ma_seed_bars is not None and windows:
            cutoff_ns = windows[0].start_ns
            for tf in ALL_TIMEFRAMES:
                bars = ma_seed_bars.get(tf)
                if bars:
                    rolling_ma.seed_klines(tf, bars, now_ns=cutoff_ns)
            rolling_ma.seed_partial_htf_from_1m(cutoff_ns)
    elif not params.needs_ma_engine:
        rolling_ma = None

    if params.dynamic_sizing_enabled:
        init_eq = float(
            initial_bankroll_usdc
            if initial_bankroll_usdc is not None
            else params.paper_initial_bankroll_usdc
        )
        running_eq = init_eq
        running_peak = init_eq
        max_dd_pct = 0.0
        results: list[WindowBacktestResult] = []
        for w in windows:
            res = _run_window(
                w,
                params,
                cancel_latency_ms=cancel_latency_ms,
                base_latency_ms=base_latency_ms,
                use_polymarket_fee_model=use_polymarket_fee_model,
                ma_engine=rolling_ma,
                bankroll_equity_usdc=running_eq,
                bankroll_peak_equity_usdc=running_peak,
            )
            results.append(res)
            running_eq = max(0.0, running_eq + res.net_pnl)
            running_peak = max(running_peak, running_eq)
            if running_peak > 1e-9:
                max_dd_pct = max(max_dd_pct, (running_peak - running_eq) / running_peak)
        summary = _aggregate_summary(
            name=name,
            results=results,
            cancel_latency_ms=cancel_latency_ms,
            base_latency_ms=base_latency_ms,
        )
        summary.initial_bankroll_usdc = init_eq
        summary.final_equity_usdc = running_eq
        summary.peak_equity_usdc = running_peak
        summary.max_drawdown_pct = max_dd_pct
        return summary

    results = [
        _run_window(
            w,
            params,
            cancel_latency_ms=cancel_latency_ms,
            base_latency_ms=base_latency_ms,
            use_polymarket_fee_model=use_polymarket_fee_model,
            ma_engine=rolling_ma,
        )
        for w in windows
    ]
    return _aggregate_summary(
        name=name,
        results=results,
        cancel_latency_ms=cancel_latency_ms,
        base_latency_ms=base_latency_ms,
    )


def run_backtest(
    params: StrategyParams,
    *,
    cancel_latency_ms: int = 50,
    base_latency_ms: int = 20,
    n_windows: int = 24,
    seed: int = 42,
    spot_file: str | None = None,
    name: str = "backtest",
    use_polymarket_fee_model: bool = False,
    ma_seed_bars: dict[Timeframe, Sequence[OHLCBar]] | None = None,
    initial_bankroll_usdc: float | None = None,
) -> BacktestSummary:
    """Run a genuine NautilusTrader 2.0 multi-window backtest for ``params``."""
    if spot_file is not None:
        windows = load_spot_file_windows(
            spot_file,
            n_windows=n_windows,
            interval_mins=params.interval_mins,
            seed=seed,
            symbol=params.symbol,
            default_sigma_1m_bps=params.default_sigma_1m_bps,
        )
    else:
        windows = generate_multi_regime_windows(
            n_windows=n_windows,
            seed=seed,
            interval_mins=params.interval_mins,
            symbol=params.symbol,
            default_sigma_1m_bps=params.default_sigma_1m_bps,
        )

    effective_seed_bars = ma_seed_bars
    if (
        spot_file is None
        and params.strategy_type == "mtf_sniper"
        and effective_seed_bars is None
        and windows
    ):
        effective_seed_bars = build_synthetic_sniper_seed_bars(
            cutoff_ns=windows[0].start_ns,
            end_spot=windows[0].spot_open,
            seed=seed,
            default_sigma_1m_bps=params.default_sigma_1m_bps,
            max_bars=params.ma_max_bars,
        )

    return _run_on_windows(
        windows,
        params,
        name=name,
        cancel_latency_ms=cancel_latency_ms,
        base_latency_ms=base_latency_ms,
        use_polymarket_fee_model=use_polymarket_fee_model,
        ma_seed_bars=effective_seed_bars,
        initial_bankroll_usdc=initial_bankroll_usdc,
    )


def run_ablation_suite(
    base_params: StrategyParams,
    *,
    n_windows: int = 24,
    seed: int = 42,
    spot_file: str | None = None,
    base_latency_ms: int = 20,
    ma_seed_bars: dict[Timeframe, Sequence[OHLCBar]] | None = None,
) -> list[BacktestSummary]:
    """Run 4 apples-to-apples latency & risk-guard ablation scenarios on identical windows.

    Scenarios:
    1. ``baseline_slow_2000ms`` — 2000ms cancel RTT, Cancel-on-Move off, unlimited flips,
       no open-cross guard, no pyramid guard (0.50), chop filter off.
    2. ``upgraded_fast_50ms`` — 50ms cancel RTT, Cancel-on-Move on, calibrated Stage-2
       guards (max_flips=1, max_open_crosses, max_pyramid_cents).
    3. ``ablation_no_cancel_on_move`` — 50ms cancel RTT, Cancel-on-Move off, calibrated
       risk guards on.
    4. ``ablation_unlimited_flips`` — 50ms cancel RTT, Cancel-on-Move on, max_flips=999
       and max_open_crosses=999.
    """
    if spot_file is not None:
        windows = load_spot_file_windows(
            spot_file,
            n_windows=n_windows,
            interval_mins=base_params.interval_mins,
            seed=seed,
            symbol=base_params.symbol,
            default_sigma_1m_bps=base_params.default_sigma_1m_bps,
        )
    else:
        windows = generate_multi_regime_windows(
            n_windows=n_windows,
            seed=seed,
            interval_mins=base_params.interval_mins,
            symbol=base_params.symbol,
            default_sigma_1m_bps=base_params.default_sigma_1m_bps,
        )

    scenarios: list[tuple[str, int, StrategyParams]] = [
        (
            "baseline_slow_2000ms",
            2000,
            base_params.model_copy(
                update={
                    "cancel_on_move_enabled": False,
                    "max_flips": 999,
                    "max_open_crosses": 999,
                    "max_pyramid_cents": 0.50,
                    "chop_filter_enabled": False,
                }
            ),
        ),
        (
            "upgraded_fast_50ms",
            50,
            base_params.model_copy(
                update={
                    "cancel_on_move_enabled": True,
                    "max_flips": 1,
                }
            ),
        ),
        (
            "ablation_no_cancel_on_move",
            50,
            base_params.model_copy(
                update={
                    "cancel_on_move_enabled": False,
                    "max_flips": 1,
                }
            ),
        ),
        (
            "ablation_unlimited_flips",
            50,
            base_params.model_copy(
                update={
                    "cancel_on_move_enabled": True,
                    "max_flips": 999,
                    "max_open_crosses": 999,
                }
            ),
        ),
    ]

    base_ma_engine: MultiTimeframeMAEngine | None = None
    if base_params.needs_ma_engine:
        base_ma_engine = MultiTimeframeMAEngine.from_params(base_params)
        if ma_seed_bars is not None and windows:
            cutoff_ns = windows[0].start_ns
            for tf in ALL_TIMEFRAMES:
                bars = ma_seed_bars.get(tf)
                if bars:
                    base_ma_engine.seed_klines(tf, bars, now_ns=cutoff_ns)
            base_ma_engine.seed_partial_htf_from_1m(cutoff_ns)

    return [
        _run_on_windows(
            windows,
            scenario_params,
            name=scenario_name,
            cancel_latency_ms=cancel_ms,
            base_latency_ms=base_latency_ms,
            ma_engine=(
                base_ma_engine.clone_seeded()
                if (base_ma_engine is not None and scenario_params.needs_ma_engine)
                else None
            ),
        )
        for scenario_name, cancel_ms, scenario_params in scenarios
    ]


__all__ = [
    "BacktestSummary",
    "MarketRegime",
    "MarketWindow",
    "RegimeStats",
    "WindowBacktestResult",
    "build_causal_seed_bars_from_1s",
    "build_synthetic_sniper_seed_bars",
    "generate_multi_regime_windows",
    "generate_sniper_benchmark_windows",
    "load_spot_file_windows",
    "run_ablation_suite",
    "run_backtest",
]
