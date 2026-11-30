#!/usr/bin/env python3
"""Reactive In-Play service v3 (`BTC 15m`, `ETH 15m`, `ETH 5m`).

Default is paper: no wallet key and no real order. ``--execute --yes`` is the
process master switch. Each strategy then uses its own ``live`` flag. The
built-in arm turns on BTC 15m and ETH 15m only. ETH 5m stays watch-only.
Depth, orders, and Telegram text are framework capabilities. A strategy only
turns a tick into an intent. The live path is first-hold only, so it does not sell.
- Connects Binance Spot + Perp WebSockets, Polymarket RTDS Chainlink USD WS, and CLOB WS + REST
  `/books` via an isolated HTTP proxy (leaving system & X/vps01 untouched).
- Aligns to Polymarket's Chainlink 60s TWAP (`twap-60s-streams`) settlement oracle via 60s rolling
  Chainlink averages + Gamma `priceToBeat` / prior `finalPrice` + final-60s Brownian-bridge TWAP.
- Simulates `TAKER_15M` (1.2s delay + realized-EV slippage guard + smart DynExit) and `MAKER_POST`
  (0% fee passive post + anti-knife momentum filter + per-window fill caps).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import signal
import sqlite3
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import websockets

from predict.core.capital_router import StrategyCapitalRouter
from predict.core.notify import AsyncTelegramNotifier
from predict.reactive_console.stats import filter_trades, format_stats_brief, load_trades
from predict.strategies.reactive_inplay import (
    ReactiveBundle,
    compute_asset_feature_frame,
    load_reactive_bundle,
    polymarket_fee,
)
from scripts.live_series import SeriesRecorder, book_levels, ensure_series_schema
from scripts.reactive_framework import (
    BLACKOUT_HOURS_UTC,
    MAX_EV_THRESHOLD,
    P_MODEL_MIN,
    REQUOTE_DRIFT_CAP_C,
    Forecast,
    Input,
    Output,
    Push,
    amplify_alpha_prob,
    build_strategy,
    encode_extra,
    ensure_extra_columns,
    format_digest,
    format_entry,
    format_exit,
    format_live_fill,
    format_live_redeem,
    format_live_settle,
    format_maker_fill,
    format_no_order,
    format_settle,
    format_startup,
    merge_extra,
    taker_entry_signal,
    taker_threshold,
)
from scripts.reactive_framework import evaluate_dyn_exit as _evaluate_dyn_exit
from scripts.reactive_live import (
    LIVE_RETRY_MIN_LEFT,
    LIVE_RETRY_SEC,
    ReactiveLiveBroker,
    assert_live_config,
    default_live_paths,
    live_entry_allowed,
    live_retryable,
    log_live_cash,
    open_live_broker,
    public_live_result,
)
from scripts.reactive_platform import (
    ProcessAlreadyRunning,
    ProcessLock,
    StrategyCatalog,
    StrategySpec,
    default_strategies,
    describe,
    load_strategies,
    star_badge,
    strategy_label,
    with_live_arm,
)
from scripts.reactive_portfolio_runtime import (
    LiveExecutionRuntime,
    PaperExecutionRuntime,
    PortfolioTick,
    realtime_bs_prob,
)

__all__ = [
    "BLACKOUT_HOURS_UTC",
    "MAX_EV_THRESHOLD",
    "P_MODEL_MIN",
    "_evaluate_dyn_exit",
    "taker_entry_signal",
    "taker_threshold",
]

LOG = logging.getLogger("reactive_paper")

RUN_TAG = "v3.16.0"
BJT_TZ = timezone(timedelta(hours=8))
LIVE_POISON_DROP_C = 2.5

# v3.8 changes (causal multi-source audit across 181 15m windows + 27 1s-tape + 30 depth windows):
#  1. Removed buggy v3.7 ob_imb (was (2*mid-1)/(1-spread), r=0.96 with ask_t0, zero alpha)
#     and laggy DB-based dp_model_60s (missed live falling knives by 7-10s).
#  2. Added LightGBM alpha-tilt alignment gate: signed (p_model_raw - p_mm) >= 0.003
#     (validated monotonic residual alpha over market mid in both H1/H2 & BTC/ETH).
#  3. Lowered P_MODEL_MIN 0.62 -> 0.58 and relaxed MAX_EV_THRESHOLD 0.04 -> 0.20 so genuine
#     high-EV alpha opportunities are not thrown away while keeping entry frequency ~94% of v3.6.
#  4. Added real-time in-memory 30s anti-knife drawdown guard (dd_30s >= -0.05) on live taker_p.
#  5. Defaulted 15m entry_policy to first-hold (Hold-to-Settlement): live DynExit cut ROI
#     nearly in half on high-confidence trades by taking profit early on 90% WR winners.
# Gate constants and V38Strategy live in scripts.reactive_framework.
MAX_MODEL_AGE_HOURS = 18

_OPEN_SRC_RANK: dict[str | None, int] = {
    None: 0,
    "missing": 0,
    "binance_raw": 1,
    "binance_minus_basis": 1,
    "binance_twap60_minus_basis": 2,
    "chainlink_boundary": 3,
    "chainlink_spot": 3,
    "chainlink_twap60": 4,
    "gamma_ptb": 5,
}

SYMBOLS_BINANCE = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
# One process shares the feeds. Per-market switches live on StrategySpec.
# Built-in defaults: BTC 15m live, ETH 15m live, ETH 5m paper, SOL 15m paper, maker off.

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
CLOB_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
RTDS_WS_URL = "wss://ws-live-data.polymarket.com"
CL_SYM_MAP = {"btc/usd": "BTC", "eth/usd": "ETH", "sol/usd": "SOL"}
BINANCE_SPOT_WS = (
    "wss://stream.binance.com:9443/stream?"
    "streams=btcusdt@kline_1s/ethusdt@kline_1s/solusdt@kline_1s"
)
BINANCE_PERP_TICKER = "https://fapi.binance.com/fapi/v1/ticker/price"
BINANCE_PERP_KLINES = "https://fapi.binance.com/fapi/v1/klines"
COINBASE_WS_URL = "wss://ws-feed.exchange.coinbase.com"
COINBASE_PRODUCTS = ("BTC-USD", "ETH-USD", "SOL-USD")
COINBASE_SYM_MAP = {"BTC-USD": "BTC", "ETH-USD": "ETH", "SOL-USD": "SOL"}


def _calibrate_live_prob(p: float, horizon_min: int) -> float:
    """Apply OOS-validated logit temperature shrinkage to align tail confidence with market vol."""
    p_c = min(0.9999, max(1e-4, float(p)))
    temp = 0.93 if horizon_min >= 15 else 0.95
    z = math.log(p_c / (1.0 - p_c))
    return 1.0 / (1.0 + math.exp(-temp * z))


def _compute_causal_momentum(
    con: sqlite3.Connection, slug: str, now_ts: float, side: str, n_ticks_back: int = 6
) -> tuple[float | None, float | None]:
    """Compute dp_model_60s and ob_imb from past market_ticks (causal, no future data).

    Args:
        con: sqlite3 connection to reactive_paper.sqlite3
        slug: window slug (e.g., 'btc-updown-15m-1795778100')
        now_ts: current timestamp
        side: 'UP' or 'DOWN' (determines sign convention)
        n_ticks_back: how many ticks back to look (typically 6 for ~60s)

    Returns:
        (dp_model_60s, ob_imb) where:
        - dp_model_60s: change in p_model over last n ticks, signed toward the bet direction
        - ob_imb: (yes_bid - (1-yes_ask)) / depth, signed toward bet direction
        Both are None if data insufficient.
    """
    sign = 1.0 if side == "UP" else -1.0

    try:
        # Fetch last n+1 ticks (need difference)
        rows = con.execute(
            """
            SELECT p_model, yes_bid, yes_ask FROM market_ticks
            WHERE slug = ? AND ts < ?
            ORDER BY ts DESC LIMIT ?
            """,
            (slug, now_ts, n_ticks_back + 2),
        ).fetchall()

        if len(rows) < 2:
            return None, None

        # Rows are in DESC order, so reverse to get chronological
        rows = list(reversed(rows))

        # dp_model: most recent minus n_ticks_back ago
        p_now = float(rows[-1][0])
        p_prev = float(rows[0][0])
        dp_model = sign * (p_now - p_prev)

        # ob_imb: order book imbalance at most recent tick
        yes_bid = float(rows[-1][1])
        yes_ask = float(rows[-1][2])
        if yes_bid > 0 and yes_ask > 0:
            # Signed imbalance: (bid_up - ask_up_inverted) / (bid_up + ask_up_inverted)
            denom = yes_bid + (1.0 - yes_ask)
            if abs(denom) > 0.01:
                ob_imb_raw = (yes_bid - (1.0 - yes_ask)) / denom
                ob_imb = sign * ob_imb_raw
            else:
                ob_imb = None
        else:
            ob_imb = None

        return dp_model, ob_imb
    except Exception as e:
        LOG.warning(f"Failed to compute causal momentum for {slug}: {e}")
        return None, None


def closed_taker_probability(
    bundle: ReactiveBundle,
    vol: np.ndarray,
    alpha: np.ndarray,
    spot: float,
    anchor: float,
    effective_seconds: float,
    market_mid: float | None = None,
) -> tuple[float, float]:
    _, mm, raw = bundle.predict_point(
        vol, alpha, spot_now=spot, spot_open=anchor, secs_to_end=effective_seconds
    )
    calibrated = _calibrate_live_prob(raw, bundle.horizon_min)
    return mm, calibrated if market_mid is None else (calibrated + market_mid) / 2


def _fmt_win_bjt(symbol: str, horizon_min: int, start_epoch: int) -> str:
    st = datetime.fromtimestamp(start_epoch, tz=BJT_TZ).strftime("%H:%M")
    en = datetime.fromtimestamp(start_epoch + horizon_min * 60, tz=BJT_TZ).strftime("%H:%M")
    return f"{symbol} {horizon_min}m {st}-{en}"


def _side_cn(side: str) -> str:
    return "📈UP" if side == "UP" else "📉DOWN"


@dataclass
class OrderbookLadder:
    _bids_map: dict[float, float] = field(default_factory=dict)
    _asks_map: dict[float, float] = field(default_factory=dict)
    _bids_cache: list[tuple[float, float]] = field(default_factory=list)
    _asks_cache: list[tuple[float, float]] = field(default_factory=list)
    _bids_dirty: bool = False
    _asks_dirty: bool = False
    best_bid: float | None = None
    best_ask: float | None = None
    updated_ts: float = 0.0

    @property
    def bids(self) -> list[tuple[float, float]]:
        if self._bids_dirty:
            self._bids_cache = sorted(self._bids_map.items(), key=lambda t: t[0], reverse=True)
            self._bids_dirty = False
        return self._bids_cache

    @bids.setter
    def bids(self, value: list[tuple[float, float]]) -> None:
        self._bids_map = {float(p): float(s) for p, s in value if float(s) > 0}
        self._bids_cache = sorted(self._bids_map.items(), key=lambda t: t[0], reverse=True)
        self._bids_dirty = False

    @property
    def asks(self) -> list[tuple[float, float]]:
        if self._asks_dirty:
            self._asks_cache = sorted(self._asks_map.items(), key=lambda t: t[0])
            self._asks_dirty = False
        return self._asks_cache

    @asks.setter
    def asks(self, value: list[tuple[float, float]]) -> None:
        self._asks_map = {float(p): float(s) for p, s in value if float(s) > 0}
        self._asks_cache = sorted(self._asks_map.items(), key=lambda t: t[0])
        self._asks_dirty = False

    def set_full(
        self, bids_raw: list[dict[str, Any]], asks_raw: list[dict[str, Any]], ts: float
    ) -> None:
        self._bids_map = {
            float(x["price"]): float(x["size"])
            for x in bids_raw
            if float(x.get("size", 0)) > 0
        }
        self._asks_map = {
            float(x["price"]): float(x["size"])
            for x in asks_raw
            if float(x.get("size", 0)) > 0
        }
        self._bids_dirty = True
        self._asks_dirty = True
        self.best_bid = max(self._bids_map) if self._bids_map else None
        self.best_ask = min(self._asks_map) if self._asks_map else None
        self.updated_ts = ts

    def apply_delta(
        self,
        side: str,
        price: float,
        size: float,
        best_bid: float | None,
        best_ask: float | None,
        ts: float,
    ) -> None:
        side_u = side.upper()
        if side_u == "BUY":
            if size <= 0:
                self._bids_map.pop(price, None)
            else:
                self._bids_map[price] = size
            self._bids_dirty = True
        elif side_u == "SELL":
            if size <= 0:
                self._asks_map.pop(price, None)
            else:
                self._asks_map[price] = size
            self._asks_dirty = True
        if best_bid is not None and best_bid > 0:
            self.best_bid = best_bid
        elif side_u == "BUY":
            self.best_bid = max(self._bids_map) if self._bids_map else None
        if best_ask is not None and best_ask > 0:
            self.best_ask = best_ask
        elif side_u == "SELL":
            self.best_ask = min(self._asks_map) if self._asks_map else None
        self.updated_ts = ts


def walk_asks_usd(
    asks: list[tuple[float, float]], target_usd: float
) -> tuple[float | None, float, float]:
    """Walk ask levels for ``target_usd`` notional -> ``(vwap, shares, filled_usd)``."""
    if not asks:
        return None, 0.0, 0.0
    rem = float(target_usd)
    shares = 0.0
    spent = 0.0
    for px, sz in asks:
        if px <= 0.0 or sz <= 0.0:
            continue
        lvl_usd = px * sz
        if lvl_usd >= rem:
            ds = rem / px
            shares += ds
            spent += rem
            rem = 0.0
            break
        shares += sz
        spent += lvl_usd
        rem -= lvl_usd
    if shares <= 0.0 or spent <= 0.0:
        return None, 0.0, 0.0
    return spent / shares, shares, spent


def walk_bids_usd(
    bids: list[tuple[float, float]], target_shares: float
) -> tuple[float | None, float]:
    """Walk bid levels selling ``target_shares`` -> ``(vwap_bid, proceeds_usd)``."""
    if not bids or target_shares <= 0.0:
        return None, 0.0
    rem = float(target_shares)
    proceeds = 0.0
    sold = 0.0
    for px, sz in bids:
        if px <= 0.0 or sz <= 0.0:
            continue
        take = min(rem, sz)
        proceeds += take * px
        sold += take
        rem -= take
        if rem <= 1e-9:
            break
    if sold <= 0.0:
        return None, 0.0
    return proceeds / sold, proceeds


@dataclass
class ActiveWindow:
    slug: str
    symbol: str
    horizon_min: int
    start_epoch: int
    end_epoch: int
    yes_token_id: str
    no_token_id: str
    condition_id: str = ""
    min_shares: float = 5.0
    tick_size: float = 0.01
    taker_fee_rate: float = 0.01
    spot_open: float | None = None
    open_source: str = "binance"
    last_ptb_check_ts: float = 0.0
    last_log_ts: float = 0.0
    last_trade_close_ts: float = 0.0
    pending_taker: bool = False
    pending_taker_side: str | None = None
    taker_entries_count: int = 0
    open_taker_id: int | None = None
    open_taker_side: str | None = None
    open_taker_shares: float = 0.0
    open_taker_cost_px: float = 0.0
    open_taker_fill_ts: float = 0.0
    taker_stopped_out: bool = False
    taker_sig_side: str | None = None
    taker_sig_streak: int = 0
    taker_exit_reason: str | None = None
    taker_exit_streak: int = 0
    pending_maker_id: int | None = None
    pending_maker_exit: bool = False
    open_maker_id: int | None = None
    open_maker_side: str | None = None
    open_maker_shares: float = 0.0
    open_maker_cost_px: float = 0.0
    open_maker_fill_ts: float = 0.0
    maker_exit_reason: str | None = None
    maker_exit_streak: int = 0
    maker_sig_side: str | None = None
    maker_sig_streak: int = 0
    last_maker_ts: float = 0.0
    last_maker_cooldown: float = 15.0
    p_history: list[tuple[float, float]] = field(default_factory=list)
    sig_ask: float | None = None
    sig_p: float | None = None
    maker_fills_count: int = 0
    maker_last_fill_side: str | None = None
    maker_last_fill_px: float | None = None
    no_order_reason: str = ""
    no_order_rank: int = 0
    no_order_pushed: bool = False
    best_forecast: Forecast | None = None
    best_forecast_rank: int = -1
    best_forecast_passed: int = 0
    best_forecast_secs_left: float = 0.0
    best_forecast_ts: float = 0.0
    forecast_saved: bool = False
    live_retry: bool = False
    live_next_ts: float = 0.0
    live_pending: bool = False
    live_last_reason: str = ""
    live_stop_pushed: bool = False
    live_attempts: int = 0
    shadow_pending: bool = False
    shadow_pending_side: str | None = None
    shadow_filled: bool = False
    shadow_side: str | None = None
    shadow_sig_side: str | None = None
    shadow_sig_streak: int = 0
    shadow_mf_pending: bool = False
    shadow_mf_filled: bool = False
    shadow_mo_pending: bool = False
    shadow_mo_filled: bool = False
    maker3s_pending: bool = False
    maker3s_filled: bool = False
    maker_fak5s_pending: bool = False
    maker_fak5s_filled: bool = False


class MarketFeedState:
    """Thread-safe asyncio single-loop state for 1m bars + 1s rolling ring buffers."""

    def __init__(self) -> None:
        # Completed 1m bars keyed by minute_epoch (ms // 60000 * 60)
        self.spot_bars: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS_BINANCE}
        self.perp_bars: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS_BINANCE}
        # 1s aggTrade buckets keyed by second_epoch: [open, high, low, close, vol, taker_buy]
        self.spot_1s: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS_BINANCE}
        self.perp_1s: dict[str, dict[int, list[float]]] = {s: {} for s in SYMBOLS_BINANCE}
        self.last_spot: dict[str, float] = {}
        self.last_perp: dict[str, float] = {}
        # Free Polymarket RTDS Chainlink USD state + Binance-minus-Chainlink basis EMA
        self.chainlink_px: dict[str, float] = {}
        self.chainlink_ts: dict[str, float] = {}
        self.chainlink_1s: dict[str, dict[int, float]] = {"BTC": {}, "ETH": {}, "SOL": {}}
        self.basis_ema: dict[str, float] = {}
        # Coinbase Exchange Spot ticker feed (cross-exchange lead-lag telemetry)
        self.coinbase_1s: dict[str, dict[int, float]] = {"BTC": {}, "ETH": {}, "SOL": {}}
        self.last_coinbase: dict[str, float] = {}
        self.last_coinbase_ts: dict[str, float] = {}
        self.spot_msg_count = 0
        self.perp_msg_count = 0
        self.clob_msg_count = 0
        self.rtds_msg_count = 0
        self.cb_msg_count = 0

    def ingest_chainlink(self, sym_short: str, feed_ms: int, value: float, recv_ts: float) -> None:
        if value <= 0.0 or not math.isfinite(value):
            return
        self.chainlink_px[sym_short] = value
        self.chainlink_ts[sym_short] = recv_ts
        self.rtds_msg_count += 1
        sec = int(round(feed_ms / 1000.0))
        cl_b = self.chainlink_1s.setdefault(sym_short, {})
        cl_b[sec] = value
        if len(cl_b) > 1200:
            cut = sec - 960
            for k in [kk for kk in cl_b if kk < cut]:
                del cl_b[k]
        sp_now = self.last_spot.get(f"{sym_short}USDT")
        if sp_now is not None and sp_now > 0.0:
            raw_basis = sp_now - value
            prev = self.basis_ema.get(sym_short)
            self.basis_ema[sym_short] = (
                raw_basis if prev is None else (0.92 * prev + 0.08 * raw_basis)
            )

    def get_live_oracle_spot(self, sym_short: str, now_ts: float) -> float:
        """Basis-corrected Chainlink-equivalent spot using real-time Binance - basis_ema."""
        sp_now = self.last_spot.get(f"{sym_short}USDT")
        cl = self.chainlink_px.get(sym_short)
        cl_ts = self.chainlink_ts.get(sym_short, 0.0)
        basis = self.basis_ema.get(sym_short)
        if cl is not None and (now_ts - cl_ts) <= 10.0:
            if sp_now is not None and basis is not None:
                eff = sp_now - basis
                if eff > 0.0 and math.isfinite(eff):
                    return eff
            return cl
        if sp_now is not None:
            return sp_now - basis if basis is not None else sp_now
        return cl or 0.0

    def ingest_kline_rows(self, sym: str, is_perp: bool, rows: list[list[Any]]) -> None:
        target = self.perp_bars[sym] if is_perp else self.spot_bars[sym]
        for r in rows:
            sec = int(int(r[0]) // 1000)
            target[sec] = [
                float(r[1]),  # open
                float(r[2]),  # high
                float(r[3]),  # low
                float(r[4]),  # close
                float(r[5]),  # volume
                float(r[9]),  # taker_buy_base
            ]
        if len(target) > 900:
            for k in sorted(target.keys())[:-750]:
                target.pop(k, None)

    def ingest_trade(
        self, sym: str, is_perp: bool, trade_ms: int, price: float, qty: float, is_buyer_maker: bool
    ) -> None:
        sec = int(trade_ms // 1000)
        tb = 0.0 if is_buyer_maker else qty
        if is_perp:
            self.last_perp[sym] = price
            self.perp_msg_count += 1
            b1s = self.perp_1s[sym]
            b1m = self.perp_bars[sym]
        else:
            self.last_spot[sym] = price
            self.spot_msg_count += 1
            b1s = self.spot_1s[sym]
            b1m = self.spot_bars[sym]

        rec = b1s.get(sec)
        if rec is None:
            b1s[sec] = [price, price, price, price, qty, tb]
        else:
            if price > rec[1]:
                rec[1] = price
            if price < rec[2]:
                rec[2] = price
            rec[3] = price
            rec[4] += qty
            rec[5] += tb

        min_sec = (sec // 60) * 60
        mrec = b1m.get(min_sec)
        if mrec is None:
            b1m[min_sec] = [price, price, price, price, qty, tb]
        else:
            if price > mrec[1]:
                mrec[1] = price
            if price < mrec[2]:
                mrec[2] = price
            mrec[3] = price
            mrec[4] += qty
            mrec[5] += tb

        # Periodic trim
        if len(b1s) > 1200:
            cut = sec - 960
            for k in [kk for kk in b1s if kk < cut]:
                del b1s[k]
        if len(b1m) > 850:
            cut_m = min_sec - 720 * 60
            for k in [kk for kk in b1m if kk < cut_m]:
                del b1m[k]

    def ingest_kline_1s(self, sym: str, is_perp: bool, k: dict[str, Any]) -> None:
        """Replace per-second OHLCV from Binance 1s kline (running or closed)."""
        price = float(k["c"])
        if price <= 0.0 or not math.isfinite(price):
            return
        sec = int(int(k["t"]) // 1000)
        o, h, low, c = float(k["o"]), float(k["h"]), float(k["l"]), price
        qty, tb = float(k["v"]), float(k.get("V") or 0.0)
        if is_perp:
            self.last_perp[sym] = price
            self.perp_msg_count += 1
            b1s = self.perp_1s[sym]
            b1m = self.perp_bars[sym]
        else:
            self.last_spot[sym] = price
            self.spot_msg_count += 1
            b1s = self.spot_1s[sym]
            b1m = self.spot_bars[sym]
        prev = b1s.get(sec)
        b1s[sec] = [o, h, low, c, qty, tb]
        if k.get("x"):
            added_vol = qty - (prev[4] if prev is not None else 0.0)
            added_tb = tb - (prev[5] if prev is not None else 0.0)
            if added_vol < 0.0:
                added_vol = qty
                added_tb = tb
            min_sec = (sec // 60) * 60
            mrec = b1m.get(min_sec)
            if mrec is None:
                b1m[min_sec] = [o, h, low, c, max(added_vol, 0.0), max(added_tb, 0.0)]
            else:
                if h > mrec[1]:
                    mrec[1] = h
                if low < mrec[2]:
                    mrec[2] = low
                mrec[3] = c
                mrec[4] += max(added_vol, 0.0)
                mrec[5] += max(added_tb, 0.0)
        if len(b1s) > 1200:
            cut = sec - 960
            for kk in [key for key in b1s if key < cut]:
                del b1s[kk]
        if len(b1m) > 850:
            cut_m = (sec // 60) * 60 - 720 * 60
            for kk in [key for key in b1m if key < cut_m]:
                del b1m[kk]

    def ingest_last_price(self, sym: str, is_perp: bool, price: float, ts_ms: int) -> None:
        """1s last-price tick without volume (REST ticker; fstream WS is silent via HK)."""
        if price <= 0.0 or not math.isfinite(price):
            return
        self.ingest_kline_1s(
            sym,
            is_perp,
            {
                "t": (int(ts_ms) // 1000) * 1000,
                "o": price,
                "h": price,
                "l": price,
                "c": price,
                "v": 0.0,
                "V": 0.0,
                "x": False,
            },
        )

    def get_window_open_price(self, sym: str, start_epoch: int) -> float | None:
        """Spot close right at boundary start_epoch (i.e. bar closing at start_epoch)."""
        prev_bar = self.spot_bars[sym].get(start_epoch - 60)
        if prev_bar is not None:
            return float(prev_bar[3])
        # Fallback to 1s bucket right at or just before start_epoch
        s1 = self.spot_1s[sym]
        for dt in range(0, 15):
            if (start_epoch - dt) in s1:
                return float(s1[start_epoch - dt][3])
        return None

    def get_oracle_open_price(self, sym_short: str, start_epoch: int) -> tuple[float | None, str]:
        """Align to Chainlink 60s TWAP [start_epoch-59, start_epoch], with ordered fallbacks."""
        cl_b = self.chainlink_1s.get(sym_short, {})
        twap_vals = [cl_b[s] for s in range(start_epoch - 59, start_epoch + 1) if s in cl_b]
        if len(twap_vals) >= 30:
            return float(sum(twap_vals) / len(twap_vals)), "chainlink_twap60"

        basis = self.basis_ema.get(sym_short)
        prev_bar = self.spot_bars[f"{sym_short}USDT"].get(start_epoch - 60)
        if prev_bar is not None and basis is not None:
            ohlc_avg = 0.25 * (prev_bar[0] + prev_bar[1] + prev_bar[2] + prev_bar[3])
            return float(ohlc_avg - basis), "binance_twap60_minus_basis"

        best_dt = 999
        best_px = None
        for dt in range(-3, 5):
            px = cl_b.get(start_epoch + dt)
            if px is not None and abs(dt) < best_dt:
                best_dt = abs(dt)
                best_px = px
        if best_px is not None:
            return float(best_px), "chainlink_boundary"
        sp_open = self.get_window_open_price(f"{sym_short}USDT", start_epoch)
        if sp_open is None:
            return None, "missing"
        if basis is not None:
            return float(sp_open - basis), "binance_minus_basis"
        return float(sp_open), "binance_raw"

    def get_twap_eval_state(
        self, sym_short: str, end_epoch: int, now_ts: float, spot_now: float
    ) -> tuple[float, float]:
        """Analytical Chainlink 60s TWAP expected value & effective remaining variance time."""
        secs_left = max(float(end_epoch) - float(now_ts), 1.0)
        if secs_left >= 60.0:
            return spot_now, max(secs_left - 40.0, 20.0)

        win_start = end_epoch - 59
        now_sec = min(int(now_ts), end_epoch)
        cl_b = self.chainlink_1s.get(sym_short, {})
        s1 = self.spot_1s.get(f"{sym_short}USDT", {})
        basis = self.basis_ema.get(sym_short, 0.0)
        obs: list[float] = []
        for s in range(win_start, now_sec + 1):
            if s in cl_b:
                obs.append(cl_b[s])
            elif s in s1:
                obs.append(s1[s][3] - basis)
        if not obs:
            return spot_now, max((secs_left / 60.0) ** 2 * (secs_left / 3.0), 1.0)
        twap_done = sum(obs) / len(obs)
        w_rem = min(max(secs_left / 60.0, 0.0), 1.0)
        w_done = 1.0 - w_rem
        spot_eff = w_done * twap_done + w_rem * spot_now
        secs_eff = max((w_rem**2) * (secs_left / 3.0), 1.0)
        return float(spot_eff), float(secs_eff)

    def get_recent_return_bps(self, sym_short: str, now_sec: int, lookback_s: int = 3) -> float:
        """Recent short-horizon Binance spot move (bps) for Maker falling-knife guard."""
        sym = f"{sym_short}USDT"
        cur = self.last_spot.get(sym)
        if cur is None or cur <= 0.0:
            return 0.0
        s1 = self.spot_1s.get(sym, {})
        ref = None
        for dt in range(lookback_s, lookback_s + 4):
            rec = s1.get(now_sec - dt)
            if rec is not None and rec[3] > 0.0:
                ref = rec[3]
                break
        if ref is None:
            return 0.0
        return float((cur / ref - 1.0) * 10000.0)

    def get_recent_sigma_1s_bps(
        self, sym_short: str, now_sec: int, lookback_s: int = 120
    ) -> float | None:
        """Causal 120s rolling realized spot volatility in bps/sqrt(sec) for lead_z gate."""
        sym = f"{sym_short}USDT"
        s1 = self.spot_1s.get(sym, {})
        if not s1:
            return None
        prev_sec: int | None = None
        prev_px = 0.0
        sq_sum = 0.0
        sq_cnt = 0
        for sec in range(now_sec - lookback_s, now_sec + 1):
            rec = s1.get(sec)
            if rec is None or rec[3] <= 0.0:
                continue
            px = float(rec[3])
            if prev_sec is not None and prev_px > 0.0:
                dt = sec - prev_sec
                if 1 <= dt <= 15:
                    r_bps = math.log(px / prev_px) * 10_000.0
                    sq_sum += (r_bps * r_bps) / float(dt)
                    sq_cnt += 1
            prev_sec = sec
            prev_px = px
        if sq_cnt < 10:
            return None
        return float(math.sqrt(sq_sum / sq_cnt))

    def get_current_1m_return_bps(self, sym_short: str, now_sec: int) -> float | None:
        """Causal current 1-minute bar return in bps (Binance spot now vs minute open)."""
        sym_u = f"{sym_short}USDT"
        cur = float(self.last_spot.get(sym_u) or 0.0)
        if cur <= 0.0:
            return None
        min_sec = (int(now_sec) // 60) * 60
        b1m = self.spot_bars.get(sym_u, {})
        mrec = b1m.get(min_sec)
        bar_open = float(mrec[0]) if mrec is not None and mrec[0] > 0.0 else None
        if bar_open is None:
            prev_rec = b1m.get(min_sec - 60)
            if prev_rec is not None and prev_rec[3] > 0.0:
                bar_open = float(prev_rec[3])
        if bar_open is None or bar_open <= 0.0:
            return None
        return float(math.log(cur / bar_open) * 10_000.0)

    def _rolling_60s_bar(
        self, buckets_1s: dict[int, list[float]], fallback_price: float, now_sec: int
    ) -> list[float]:
        vals = [buckets_1s[s] for s in range(now_sec - 59, now_sec + 1) if s in buckets_1s]
        if not vals:
            return [fallback_price, fallback_price, fallback_price, fallback_price, 0.0, 0.0]
        o = vals[0][0]
        h = max(v[1] for v in vals)
        low = min(v[2] for v in vals)
        c = vals[-1][3]
        vol = sum(v[4] for v in vals)
        tb = sum(v[5] for v in vals)
        return [o, h, low, c, max(vol, 1e-9), max(tb, 0.0)]

    def ingest_coinbase(self, sym_short: str, price: float, recv_ts: float) -> None:
        """Record a Coinbase spot ticker price causally at receive time."""
        if price <= 0.0 or not math.isfinite(price):
            return
        sec = int(recv_ts)
        buf = self.coinbase_1s.setdefault(sym_short, {})
        buf[sec] = price
        self.last_coinbase[sym_short] = price
        self.last_coinbase_ts[sym_short] = recv_ts
        self.cb_msg_count += 1
        if len(buf) > 720:
            cut = sec - 600
            for kk in [k for k in buf if k < cut]:
                del buf[kk]

    def get_coinbase_telemetry(
        self, sym_short: str, now_sec: int, lookback_s: int = 5
    ) -> tuple[float | None, float | None, float | None]:
        """Return causal (cb_px, cb_premium_bps, cb_lead_5s_bps) vs Binance spot."""
        cb_px = self.last_coinbase.get(sym_short)
        cb_ts = self.last_coinbase_ts.get(sym_short, 0.0)
        if cb_px is None or (now_sec - cb_ts) > 15.0:
            return None, None, None
        sp_px = self.last_spot.get(f"{sym_short}USDT")
        prem_bps = (
            float((cb_px / sp_px - 1.0) * 10000.0)
            if (sp_px is not None and sp_px > 0.0)
            else None
        )
        cb_buf = self.coinbase_1s.get(sym_short, {})
        cb_ref = None
        for dt in range(lookback_s, lookback_s + 5):
            v = cb_buf.get(now_sec - dt)
            if v is not None and v > 0.0:
                cb_ref = v
                break
        lead_bps = None
        if cb_ref is not None:
            cb_ret = (cb_px / cb_ref - 1.0) * 10000.0
            bn_ret = self.get_recent_return_bps(sym_short, now_sec, lookback_s)
            lead_bps = float(cb_ret - bn_ret)
        return float(cb_px), prem_bps, lead_bps

    def build_live_frames(self, now_sec: int) -> dict[str, pd.DataFrame] | None:
        """Build 500-row aligned DataFrames keyed by short symbol ('BTC', 'ETH', 'SOL')."""
        cur_min = (now_sec // 60) * 60
        out: dict[str, pd.DataFrame] = {}
        for sym in SYMBOLS_BINANCE:
            short = sym[:-4]
            sp_b = self.spot_bars[sym]
            pp_b = self.perp_bars[sym]
            keys = sorted(k for k in sp_b if k < cur_min and k in pp_b)[-499:]
            if len(keys) < 300:
                if short in ("BTC", "ETH"):
                    return None
                continue
            rows = []
            ts_list = []
            for k in keys:
                sb = sp_b[k]
                pb = pp_b[k]
                rows.append(
                    [
                        sb[0],
                        sb[1],
                        sb[2],
                        sb[3],
                        sb[4],
                        sb[5],
                        pb[0],
                        pb[1],
                        pb[2],
                        pb[3],
                        pb[4],
                        pb[5],
                    ]
                )
                ts_list.append(k)
            sp_now = self.last_spot.get(sym, rows[-1][3])
            pp_now = self.last_perp.get(sym, rows[-1][9])
            live_sp = self._rolling_60s_bar(self.spot_1s[sym], sp_now, now_sec)
            if live_sp[4] <= 1e-8:
                cur_sp = sp_b.get(cur_min)
                if cur_sp is not None and cur_sp[4] > 1e-8:
                    live_sp = list(cur_sp)
                else:
                    live_sp[4] = 1e-9
            live_pp = self._rolling_60s_bar(self.perp_1s[sym], pp_now, now_sec)
            if live_pp[4] <= 1e-8:
                cur_pp = pp_b.get(cur_min)
                if cur_pp is not None and cur_pp[4] > 1e-8:
                    live_pp = list(cur_pp)
            # Ensure latest close reflects latest tick even if 1s gap
            live_sp[3] = sp_now
            live_sp[1] = max(live_sp[1], sp_now)
            live_sp[2] = min(live_sp[2], sp_now)
            live_pp[3] = pp_now
            live_pp[1] = max(live_pp[1], pp_now)
            live_pp[2] = min(live_pp[2], pp_now)
            rows.append(live_sp + live_pp)
            ts_list.append(cur_min)
            lag_s = (cur_min - 60) - keys[-1]
            if lag_s > 180:
                now_mono = time.monotonic()
                if now_mono - getattr(self, "_last_perp_lag_warn_ts", 0.0) >= 60.0:
                    self._last_perp_lag_warn_ts = now_mono
                    LOG.warning(
                        "Bar alignment lag for %s: latest aligned 1m bar is %ds behind (spot_max=%s perp_max=%s)",
                        sym,
                        lag_s,
                        max(sp_b) if sp_b else None,
                        max(pp_b) if pp_b else None,
                    )

            cols = [
                "open",
                "high",
                "low",
                "close",
                "volume",
                "taker_buy_base",
                "p_open",
                "p_high",
                "p_low",
                "p_close",
                "p_volume",
                "p_taker_buy_base",
            ]
            idx = pd.to_datetime(ts_list, unit="s", utc=True)
            out[short] = pd.DataFrame(np.asarray(rows, dtype=np.float64), columns=cols, index=idx)
        if "BTC" not in out or "ETH" not in out:
            return None
        return out

    def build_live_pair_frames(self, now_sec: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Backwards-compatible (BTC, ETH) pair accessor."""
        frames = self.build_live_frames(now_sec)
        if frames is None:
            return None
        return frames["BTC"], frames["ETH"]

    def get_asset_d_slope_5s(self, sym_short: str, now_sec: int) -> float:
        """Compute causal 5s EMA slope inflection for a specific spot symbol."""
        sym = f"{sym_short}USDT"
        s1 = self.spot_1s.get(sym, {})
        if len(s1) < 120:
            return 0.0
        prices: list[float] = []
        last_p = self.last_spot.get(sym, 0.0)
        for s in range(now_sec - 300, now_sec + 1):
            rec = s1.get(s)
            if rec is not None:
                last_p = rec[3]
            if last_p > 0:
                prices.append(last_p)
        n = len(prices)
        if n < 60:
            return 0.0
        arr = np.asarray(prices, dtype=np.float64)
        log_arr = np.log(arr)
        r1 = np.diff(log_arr)
        std_val = float(np.std(r1, ddof=1)) if len(r1) >= 2 else 0.0
        v5m = std_val if (math.isfinite(std_val) and std_val > 1e-6) else 1e-6
        alpha = 2.0 / 6.0
        one_m = 1.0 - alpha
        ema = np.empty(n, dtype=np.float64)
        cur = float(arr[0])
        ema[0] = cur
        for i in range(1, n):
            cur = alpha * float(arr[i]) + one_m * cur
            ema[i] = cur
        s5 = np.clip(np.diff(np.log(ema)) / v5m, -6.0, 6.0)
        if len(s5) >= 4:
            v_last = float(s5[-1])
            v_prev = float(s5[-4])
            if math.isfinite(v_last) and math.isfinite(v_prev):
                return float(np.clip(v_last - v_prev, -6.0, 6.0))
        return 0.0

    def compute_btc_tbi_15s(self, now_sec: int) -> float:
        """Compute causal BTC 15s spot taker buy imbalance."""
        s1_btc = self.spot_1s["BTCUSDT"]
        tot_v = 0.0
        tot_tb = 0.0
        for s in range(now_sec - 14, now_sec + 1):
            rec = s1_btc.get(s)
            if rec is not None:
                tot_v += rec[4]
                tot_tb += rec[5]
        if tot_v > 0:
            return float(np.clip(2.0 * tot_tb / tot_v - 1.0, -1.0, 1.0))
        return 0.0

    def compute_1s_micro_telemetry(self, now_sec: int) -> tuple[float, float]:
        """Compute live telemetry (eth_d_slope_5s, btc_tbi_15s) strictly causally."""
        return self.get_asset_d_slope_5s("ETH", now_sec), self.compute_btc_tbi_15s(now_sec)


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=20.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
    con.execute("PRAGMA busy_timeout=5000;")
    con.execute("PRAGMA cache_size=-65536;")
    con.execute("PRAGMA temp_store=MEMORY;")
    con.execute("PRAGMA wal_autocheckpoint=0;")
    con.execute("PRAGMA journal_size_limit=67108864;")
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS windows (
            slug TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            start_epoch INTEGER NOT NULL,
            end_epoch INTEGER NOT NULL,
            yes_token_id TEXT NOT NULL,
            no_token_id TEXT NOT NULL,
            taker_fee_rate REAL NOT NULL,
            spot_open REAL,
            spot_end REAL,
            up_won INTEGER,
            resolved_at TEXT,
            first_seen_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS market_ticks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            slug TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            secs_to_end REAL NOT NULL,
            spot_now REAL NOT NULL,
            p_bs_rt REAL NOT NULL,
            p_mm_rt REAL NOT NULL,
            p_model REAL NOT NULL,
            yes_bid REAL,
            yes_ask REAL,
            no_bid REAL,
            no_ask REAL,
            mid_yes REAL,
            spread_c REAL,
            lambda_mm REAL,
            eth_d_slope_5s REAL,
            btc_tbi_15s REAL
        );
        CREATE INDEX IF NOT EXISTS idx_ticks_slug ON market_ticks(slug, ts);

        CREATE TABLE IF NOT EXISTS taker_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            side TEXT NOT NULL,
            trigger_ts REAL NOT NULL,
            secs_to_end_entry REAL NOT NULL,
            p_mm_entry REAL NOT NULL,
            p_model_entry REAL NOT NULL,
            ask_t0 REAL NOT NULL,
            ev_t0 REAL NOT NULL,
            fill_ts REAL,
            fill_px_1200ms REAL,
            fill_shares REAL,
            fill_cost_usd REAL,
            slip_1200ms_c REAL,
            eth_d_slope_5s REAL,
            btc_tbi_15s REAL,
            exit_triggered INTEGER NOT NULL DEFAULT 0,
            exit_ts REAL,
            exit_px_1200ms REAL,
            exit_net_usd REAL,
            exit_pnl_usd REAL,
            hold_pnl_usd REAL,
            up_won INTEGER,
            settled INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_taker_settled ON taker_trades(settled, slug);

        CREATE TABLE IF NOT EXISTS maker_orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            slug TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            side TEXT NOT NULL,
            post_ts REAL NOT NULL,
            secs_to_end_post REAL NOT NULL,
            limit_px REAL NOT NULL,
            p_model_post REAL NOT NULL,
            ev_post REAL NOT NULL,
            notional_usd REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'OPEN',
            done_ts REAL,
            cancel_reason TEXT,
            fill_shares REAL,
            hold_pnl_usd REAL,
            up_won INTEGER,
            settled INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_maker_settled ON maker_orders(settled, slug);

        CREATE TABLE IF NOT EXISTS window_forecasts (
            slug TEXT NOT NULL,
            run_tag TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            traded INTEGER NOT NULL DEFAULT 0,
            pred_side TEXT NOT NULL,
            p_mm REAL NOT NULL,
            p_model REAL NOT NULL,
            alpha_tilt REAL,
            ask_px REAL,
            ev REAL,
            secs_to_end REAL NOT NULL,
            gates_passed INTEGER NOT NULL DEFAULT 0,
            block_reason TEXT,
            recorded_ts REAL NOT NULL,
            up_won INTEGER,
            pred_correct INTEGER,
            hypo_hold_pnl_usd REAL,
            settled INTEGER NOT NULL DEFAULT 0,
            extra_json TEXT,
            PRIMARY KEY (slug, run_tag)
        );
        CREATE INDEX IF NOT EXISTS idx_forecasts_settled ON window_forecasts(settled, slug);

        CREATE TABLE IF NOT EXISTS shadow_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            strategy_name TEXT NOT NULL,
            kind TEXT NOT NULL,
            slug TEXT NOT NULL,
            symbol TEXT NOT NULL,
            horizon_min INTEGER NOT NULL,
            side TEXT NOT NULL,
            trigger_ts REAL NOT NULL,
            secs_to_end_entry REAL NOT NULL,
            p_bs_entry REAL,
            ask_t0 REAL NOT NULL,
            fill_ts REAL,
            fill_px_1200ms REAL,
            fill_shares REAL,
            fill_cost_usd REAL,
            slip_1200ms_c REAL,
            hold_pnl_usd REAL,
            up_won INTEGER,
            settled INTEGER NOT NULL DEFAULT 0,
            run_tag TEXT,
            extra_json TEXT,
            UNIQUE(strategy_name, slug)
        );
        CREATE INDEX IF NOT EXISTS idx_shadow_settled ON shadow_trades(settled, slug);
        """
    )
    cols_w = {r[1] for r in con.execute("PRAGMA table_info(windows)").fetchall()}
    if "open_source" not in cols_w:
        con.execute("ALTER TABLE windows ADD COLUMN open_source TEXT")
    cols_t = {r[1] for r in con.execute("PRAGMA table_info(taker_trades)").fetchall()}
    if "run_tag" not in cols_t:
        con.execute("ALTER TABLE taker_trades ADD COLUMN run_tag TEXT")
    if "exit_reason" not in cols_t:
        con.execute("ALTER TABLE taker_trades ADD COLUMN exit_reason TEXT")
    if "strategy_name" not in cols_t:
        con.execute("ALTER TABLE taker_trades ADD COLUMN strategy_name TEXT")
    cols_m = {r[1] for r in con.execute("PRAGMA table_info(maker_orders)").fetchall()}
    if "run_tag" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN run_tag TEXT")
    if "strategy_name" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN strategy_name TEXT")
    if "exit_triggered" not in cols_m:
        con.execute(
            "ALTER TABLE maker_orders ADD COLUMN exit_triggered INTEGER NOT NULL DEFAULT 0"
        )
    if "exit_ts" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN exit_ts REAL")
    if "exit_px_1200ms" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN exit_px_1200ms REAL")
    if "exit_net_usd" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN exit_net_usd REAL")
    if "exit_pnl_usd" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN exit_pnl_usd REAL")
    if "exit_reason" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN exit_reason TEXT")
    if "markout_10s_c" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN markout_10s_c REAL")
    ensure_extra_columns(con)
    # Lightweight indexes on small operational tables to avoid rollover/digest full scans
    con.executescript(
        """
        CREATE INDEX IF NOT EXISTS idx_windows_unsettled ON windows(up_won, end_epoch);
        CREATE INDEX IF NOT EXISTS idx_windows_end_epoch ON windows(end_epoch);
        CREATE INDEX IF NOT EXISTS idx_taker_slug ON taker_trades(slug);
        CREATE INDEX IF NOT EXISTS idx_taker_run_tag ON taker_trades(run_tag, settled);
        CREATE INDEX IF NOT EXISTS idx_maker_slug ON maker_orders(slug);
        CREATE INDEX IF NOT EXISTS idx_maker_run_tag ON maker_orders(run_tag, settled);
        CREATE INDEX IF NOT EXISTS idx_forecasts_run_tag ON window_forecasts(run_tag, settled);
        CREATE INDEX IF NOT EXISTS idx_shadow_run_tag ON shadow_trades(run_tag, settled);
        """
    )
    PaperExecutionRuntime.ensure_schema(con)
    LiveExecutionRuntime.ensure_schema(con)
    con.commit()
    ensure_series_schema(con)
    return con


class ReactivePaperService:
    def __init__(
        self,
        *,
        model_dir: Path,
        db_path: Path,
        proxy: str | None,
        stake_usd: float = 10.0,
        taker_min_ev: float = 0.012,
        maker_min_ev: float = 0.035,
        maker_5m_min_ev: float = 0.055,
        max_maker_fills: int = 1,
        max_taker_entries: int = 2,
        eth_taker_policy: str = "first-hold",
        taker_entry_model: str = "rolling",
        telegram: bool = False,
        env_file: Path | None = None,
        strategies: list[StrategySpec] | None = None,
        strategies_path: Path | None = None,
        arm_live: bool = False,
        live: ReactiveLiveBroker | None = None,
        live_retry_enabled: bool = False,
    ) -> None:
        self.model_dir = model_dir
        self.db_path = db_path
        self.proxy = proxy
        self.stake_usd = stake_usd
        self.taker_min_ev = taker_min_ev
        self.maker_min_ev = maker_min_ev
        self.maker_5m_min_ev = maker_5m_min_ev
        self.max_maker_fills = max(1, int(max_maker_fills))
        self.max_taker_entries = max(1, int(max_taker_entries))
        if eth_taker_policy not in ("baseline", "first-dyn", "first-hold"):
            raise ValueError(f"Unknown ETH 15m Taker policy: {eth_taker_policy}")
        self.eth_taker_policy = eth_taker_policy
        if taker_entry_model not in ("rolling", "closed", "closed-mid"):
            raise ValueError(f"Unknown Taker entry model: {taker_entry_model}")
        self.taker_entry_model = taker_entry_model
        self.run_tag = (
            RUN_TAG if eth_taker_policy == "first-hold" else f"{RUN_TAG}-{eth_taker_policy}"
        )

        if taker_entry_model != "rolling":
            self.run_tag += f"-{taker_entry_model}"

        specs = strategies if strategies is not None else default_strategies(
            stake_usd=stake_usd,
            taker_min_ev=taker_min_ev,
            maker_min_ev=maker_min_ev,
            maker_5m_min_ev=maker_5m_min_ev,
            max_taker_entries=self.max_taker_entries,
            max_maker_fills=self.max_maker_fills,
            eth_entry_policy=eth_taker_policy,
            entry_model=taker_entry_model,
            arm_live=arm_live,
        )
        self.catalog = StrategyCatalog(specs, strategies_path, armed=arm_live)
        self._bundle_miss: set[tuple[str, int]] = set()
        self._bundle_mtimes: dict[tuple[str, int], float] = {}
        self._last_model_check_ts: float = time.time()
        self.bundles: dict[tuple[str, int], ReactiveBundle] = {}
        for spec in self.catalog.primary_specs():
            if not spec.enabled:
                continue
            try:
                self.bundles[spec.market] = load_reactive_bundle(
                    model_dir, spec.symbol.lower(), spec.horizon_min
                )
                self._record_bundle_mtime(spec.symbol, spec.horizon_min)
            except FileNotFoundError:
                if spec.kind == "bs-htf-5m":
                    self._bundle_miss.add(spec.market)
                    LOG.info(
                        "无模型策略 %s (%s %dm) 将使用实时 Black-Scholes 概率",
                        spec.name,
                        spec.symbol,
                        spec.horizon_min,
                    )
                else:
                    raise
        LOG.info("策略 %s", describe(self.catalog.specs))

        # Phase 1: Check model freshness
        self._check_model_freshness()
        self.feed = MarketFeedState()
        self.books: dict[str, OrderbookLadder] = {}
        self.windows: dict[tuple[str, int], ActiveWindow] = {}
        self.maker_live: dict[int, dict[str, Any]] = {}
        self.latest_taker: dict[tuple[str, int], tuple[str, float, float]] = {}
        self.con = _init_db(db_path)
        self.series = SeriesRecorder()
        self.stop_event = asyncio.Event()
        self.ws_resub_event = asyncio.Event()
        self.start_ts = time.time()
        self.last_digest_ts = time.time()
        self._last_series_flush_ts = time.time()
        self.tg = AsyncTelegramNotifier(
            enabled=telegram,
            env_path=env_file,
            enable_status_card=False,
        )
        self.push = Push(self.tg.enqueue, enabled=self.catalog.notifications.enabled)
        router_skip_hrs: dict[str, set[int]] = {}
        for _ps in self.catalog.portfolio_specs():
            _ex = getattr(_ps, "extra", {}) or {}
            _th = _ex.get("toxic_utc_hours")
            _ts = float(_ex.get("toxic_hour_scale", 0.0))
            if _th and _ts <= 0.0:
                router_skip_hrs[_ps.name] = {int(h) for h in _th}
        self.capital_router = StrategyCapitalRouter(
            h_cut=3.0,
            drift=0.03,
            enabled=True,
            skip_utc_hours=router_skip_hrs,
        )
        self.portfolio_paper = PaperExecutionRuntime(
            con=self.con,
            push=self.push,
            run_tag=self.run_tag,
            capital_router=self.capital_router,
            ignore_toxic_hours=True,
        )
        n_hydrated = self.capital_router.hydrate_from_db(self.con, lookback_hours=48.0)
        LOG.info(
            "[ROUTER INIT] mode=%s h_cut=%.1f drift=%.2f hydrated=%d | %s",
            "LIVE" if self.capital_router.enabled else "SHADOW",
            self.capital_router.h_cut,
            self.capital_router.drift,
            n_hydrated,
            self.capital_router.summary_line(),
        )
        self.live = live
        self.portfolio_live: LiveExecutionRuntime | None = (
            LiveExecutionRuntime(
                executor=live.executor,
                con=self.con,
                push=self.push,
                run_tag=self.run_tag,
                capital_router=self.capital_router,
            )
            if live is not None
            else None
        )
        self.live_retry_enabled = bool(live_retry_enabled)
        self._strategy_objs: dict[tuple[str, int], Any] = {}
        self.shadow_strategies: dict[tuple[str, int], tuple[StrategySpec, Any]] = {}
        for _sym in ("BTC", "ETH"):
            _is_btc = _sym == "BTC"
            _sh_spec = StrategySpec(
                name=f"{_sym.lower()}-15m-hifav",
                symbol=_sym,
                horizon_min=15,
                taker=True,
                maker=False,
                stake_usd=stake_usd,
                min_entry_price=0.75,
                max_entry_price=0.85,
                cross_rel_min=-0.05,
                kind="hi-fav-15m",
                live=False,
                extra={
                    # v3.16.0 (W1 49.75h causal audit):
                    # - BTC tightened to <=360s & p_bs >= ask-2c (flips -$28.73 -> +$20.45 MF / +$27.25 MO 90% WR)
                    # - ETH restored to p_bs >= ask-10c & <=300s with cur1m >= 0.0bp (+$67.97 FB MF, 89.8% WR, P>0=99.7%)
                    "max_secs_left": 360.0 if _is_btc else 300.0,
                    "cur1m_min_bps": -1.0 if _is_btc else 0.0,
                    "p_bs_floor_gap": -0.02 if _is_btc else -0.10,
                    "fak_slip_cap_c": 2.50 if _is_btc else 1.50,
                    "maker_only_shadow": _is_btc,
                    "blackout_utc_hours": [],
                    "starred": True,
                    "star_tier": 1 if _is_btc else 2,
                },
            )
            self.shadow_strategies[(_sym, 15)] = (_sh_spec, build_strategy(_sh_spec))
        if telegram and not self.tg.enabled:
            LOG.warning("Telegram enabled but TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID missing")

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            proxy=self.proxy,
            timeout=8.0,
            headers={"User-Agent": "predict-reactive-paper/1.0"},
        )

    def _refresh_strategies(self) -> None:
        before = self.catalog.last_error
        if self.catalog.maybe_reload():
            self._bundle_miss.clear()
            self.push.enabled = self.catalog.notifications.enabled
            LOG.info("策略与推送配置已重载 %s", describe(self.catalog.specs))
        elif self.catalog.last_error and self.catalog.last_error != before:
            LOG.warning("策略文件未采用: %s", self.catalog.last_error)

    def _bundle_meta_path(self, symbol: str, horizon_min: int) -> Path:
        return self.model_dir / f"{symbol.lower()}_{int(horizon_min)}m_meta.json"

    def _record_bundle_mtime(self, symbol: str, horizon_min: int) -> None:
        meta_path = self._bundle_meta_path(symbol, horizon_min)
        if meta_path.exists():
            self._bundle_mtimes[(symbol, horizon_min)] = meta_path.stat().st_mtime

    def _refresh_models(self, now_ts: float, interval_sec: float = 60.0) -> int:
        """Hot-reload updated LightGBM bundles in-place without restarting live WebSockets."""
        if (now_ts - getattr(self, "_last_model_check_ts", 0.0)) < interval_sec:
            return 0
        self._last_model_check_ts = now_ts
        reloaded = 0
        mtimes = getattr(self, "_bundle_mtimes", {})
        for key in list(self.bundles.keys()):
            sym, h_min = key
            meta_path = self._bundle_meta_path(sym, h_min)
            if not meta_path.exists():
                continue
            try:
                mtime = meta_path.stat().st_mtime
            except OSError:
                continue
            if mtime <= mtimes.get(key, 0.0):
                continue
            try:
                new_bundle = load_reactive_bundle(self.model_dir, sym.lower(), h_min)
                self.bundles[key] = new_bundle
                mtimes[key] = mtime
                reloaded += 1
                LOG.info(
                    "[MODEL HOT-RELOAD] %s %dm val_end=%s dLL=%+.6f",
                    sym,
                    h_min,
                    new_bundle.meta.get("val_end", "?"),
                    float(new_bundle.meta.get("val_dll_alpha", 0.0)),
                )
            except Exception:
                LOG.warning("[MODEL HOT-RELOAD] failed for %s %dm", sym, h_min, exc_info=True)
        return reloaded

    def _ensure_bundle(self, symbol: str, horizon_min: int) -> bool:
        key = (symbol, horizon_min)
        if key in self.bundles:
            return True
        if key in self._bundle_miss:
            return False
        try:
            self.bundles[key] = load_reactive_bundle(self.model_dir, symbol.lower(), horizon_min)
            self._record_bundle_mtime(symbol, horizon_min)
        except Exception:
            self._bundle_miss.add(key)
            LOG.warning("无法加载 %s %sm 模型", symbol, horizon_min, exc_info=True)
            return False
        return True

    def _strategy_for(self, spec: StrategySpec) -> Any:
        current = self._strategy_objs.get(spec.market)
        if current is None or current.spec != spec:
            current = build_strategy(spec)
            self._strategy_objs[spec.market] = current
        return current

    def _net_bid(self, token_id: str, shares: float, fee_rate: float) -> float | None:
        if shares <= 0.0:
            return None
        lad = self.books.get(token_id)
        if not lad or lad.best_bid is None:
            return None
        bid_vwap, _ = walk_bids_usd(lad.bids, shares)
        if bid_vwap is None:
            return None
        return bid_vwap - float(polymarket_fee(bid_vwap, fee_rate))

    def _primary_strategy_name(self, symbol: str, horizon_min: int) -> str:
        cat = getattr(self, "catalog", None)
        spec = cat.get(symbol, horizon_min) if cat is not None else None
        if spec is not None:
            return spec.name
        return f"{symbol.lower()}-{horizon_min}m"

    def _primary_strategy_label(self, symbol: str, horizon_min: int) -> str:
        cat = getattr(self, "catalog", None)
        spec = cat.get(symbol, horizon_min) if cat is not None else None
        if spec is not None:
            return strategy_label(spec)
        return f"{symbol.lower()}-{horizon_min}m"

    def _strategy_label_by_name(self, name: str) -> str:
        cat = getattr(self, "catalog", None)
        if cat is not None:
            spec = cat.get_by_name(name)
            if spec is not None:
                return strategy_label(spec)
        for sh_spec, _ in getattr(self, "shadow_strategies", {}).values():
            if name in (sh_spec.name, f"{sh_spec.name}-mf", f"{sh_spec.name}-mo"):
                badge = star_badge(sh_spec)
                return f"{badge}{name}" if badge else name
        for suffix in ("-maker3s", "-v38-mf5s"):
            if name.endswith(suffix) and cat is not None:
                parent = cat.get_by_name(name[: -len(suffix)])
                if parent is not None:
                    badge = star_badge(parent)
                    return f"{badge}{name}" if badge else name
        return name

    def _decision_specs(self) -> list[StrategySpec]:
        specs = list(self.catalog.primary_specs())
        known = {spec.market for spec in specs}
        for (sym, horizon), w in self.windows.items():
            if (sym, horizon) in known:
                continue
            held = (
                w.open_taker_id is not None
                or w.pending_taker
                or w.open_maker_id is not None
                or w.pending_maker_id is not None
                or w.pending_maker_exit
            )
            if not held:
                continue
            specs.append(
                StrategySpec(
                    f"{sym.lower()}-{horizon}m-held",
                    sym,
                    horizon,
                    enabled=False,
                    taker=False,
                    maker=False,
                )
            )
        return specs

    def _check_model_freshness(self) -> None:
        """Phase 1: Verify models are fresh (within MAX_MODEL_AGE_HOURS of val_end).

        v3.3 diagnosis: models with val_end=2026-11-27 00:45 performed poorly when
        trading 24+ hours later. This check warns if models are stale.
        """
        now = datetime.now(UTC)
        for (sym, horizon), bundle in self.bundles.items():
            val_end_str = bundle.meta.get("val_end")
            if val_end_str:
                # Parse val_end (format: "2026-11-27 00:45:00+00:00")
                val_end = datetime.fromisoformat(val_end_str.replace("+00:00", "+00:00"))
                age_hours = (now - val_end).total_seconds() / 3600.0
                if age_hours > MAX_MODEL_AGE_HOURS:
                    LOG.warning(
                        f"Model {sym} {horizon}m is stale: val_end={val_end_str}, "
                        f"age={age_hours:.1f}h > {MAX_MODEL_AGE_HOURS}h. "
                        f"Consider retraining with scripts/train_reactive_models.py"
                    )
                else:
                    LOG.info(
                        "Model %s %sm is fresh: val_end=%s, age=%.1fh",
                        sym,
                        horizon,
                        val_end_str,
                        age_hours,
                    )

    async def hydrate_history(self, cli: httpx.AsyncClient) -> None:
        for sym in SYMBOLS_BINANCE:
            r_sp = await cli.get(
                "https://data-api.binance.vision/api/v3/klines",
                params={"symbol": sym, "interval": "1m", "limit": 720},
            )
            r_sp.raise_for_status()
            spot_rows = r_sp.json()
            received = time.time()
            self.feed.ingest_kline_rows(sym, False, spot_rows)
            self.series.record_kline_seed(sym, False, spot_rows, received)

            r_pp = await cli.get(
                "https://fapi.binance.com/fapi/v1/klines",
                params={"symbol": sym, "interval": "1m", "limit": 720},
            )
            r_pp.raise_for_status()
            perp_rows = r_pp.json()
            received = time.time()
            self.feed.ingest_kline_rows(sym, True, perp_rows)
            self.series.record_kline_seed(sym, True, perp_rows, received)

            last_bar = self.feed.spot_bars[sym][max(self.feed.spot_bars[sym].keys())]
            self.feed.last_spot[sym] = last_bar[3]
            last_p = self.feed.perp_bars[sym][max(self.feed.perp_bars[sym].keys())]
            self.feed.last_perp[sym] = last_p[3]
        LOG.info(
            "Hydrated 720m history | BTC=%.2f ETH=%.2f SOL=%.2f | proxy=%s",
            self.feed.last_spot.get("BTCUSDT", 0.0),
            self.feed.last_spot.get("ETHUSDT", 0.0),
            self.feed.last_spot.get("SOLUSDT", 0.0),
            self.proxy or "DIRECT",
        )
        await self._flush_series_chunked(chunk_size=250)
        # 冷启动预热近 15 分钟 Chainlink 1s 序列，避免刚重启时退化到 binance_twap60_minus_basis
        try:
            cutoff_ts = time.time() - 900.0
            cl_rows = self.con.execute(
                "SELECT symbol, payload, recv_ts FROM feed_events "
                "WHERE kind='chainlink' AND recv_ts >= ? ORDER BY recv_ts ASC",
                (cutoff_ts,),
            ).fetchall()
            warm_n = 0
            for _sym_col, raw_payload, recv_ts in cl_rows:
                try:
                    ev = json.loads(raw_payload)
                    sym_short = str(ev.get("sym") or _sym_col or "").upper()
                    feed_ms = int(ev["feed_ms"])
                    val = float(ev["value"])
                    if sym_short and val > 0.0:
                        self.feed.ingest_chainlink(sym_short, feed_ms, val, float(recv_ts))
                        warm_n += 1
                except Exception:
                    continue
            if warm_n > 0:
                LOG.info("Warm-hydrated %d Chainlink 1s ticks from SQLite (last 15m)", warm_n)
        except Exception as exc:
            LOG.debug("Chainlink warm-hydrate skipped: %s", exc)

    async def _run_binance_ws(self, url: str, is_perp: bool, name: str) -> None:
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    url,
                    proxy=self.proxy,
                    ping_interval=20,
                    ping_timeout=10,
                    open_timeout=12,
                ) as ws:
                    LOG.info("Connected %s WS", name)
                    while not self.stop_event.is_set():
                        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        msg = json.loads(raw)
                        d = msg.get("data") or msg
                        k = d.get("k") if isinstance(d, dict) else None
                        if isinstance(k, dict):
                            sym = str(k.get("s") or d.get("s") or "")
                            if sym in SYMBOLS_BINANCE:
                                self.feed.ingest_kline_1s(sym, is_perp, k)
                                self.series.record_kline(sym, is_perp, k, time.time())
                                if (
                                    not is_perp
                                    and self.portfolio_live is not None
                                    and self.portfolio_live._open_orders
                                ):
                                    now_ws = time.time()
                                    s_short = sym[:-4]
                                    r3_ws = self.feed.get_recent_return_bps(
                                        s_short, int(now_ws), 3
                                    )
                                    self.portfolio_live.on_spot_ws_tick(s_short, r3_ws, now_ws)
                                continue
                        sym = d.get("s") if isinstance(d, dict) else None
                        if sym in SYMBOLS_BINANCE and "p" in d and "q" in d:
                            self.feed.ingest_trade(
                                sym,
                                is_perp=is_perp,
                                trade_ms=int(d["T"]),
                                price=float(d["p"]),
                                qty=float(d["q"]),
                                is_buyer_maker=bool(d["m"]),
                            )
                            self.series.record_trade(
                                sym,
                                is_perp,
                                int(d["T"]),
                                float(d["p"]),
                                float(d["q"]),
                                bool(d["m"]),
                                time.time(),
                            )
                            if (
                                not is_perp
                                and self.portfolio_live is not None
                                and self.portfolio_live._open_orders
                            ):
                                now_ws = time.time()
                                s_short = sym[:-4]
                                r3_ws = self.feed.get_recent_return_bps(
                                    s_short, int(now_ws), 3
                                )
                                self.portfolio_live.on_spot_ws_tick(s_short, r3_ws, now_ws)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("%s WS reconnect (%s)", name, exc)
                await asyncio.sleep(2.0)

    async def _run_binance_perp_ticker(self) -> None:
        """Poll fapi 1m klines (limit=2) every 2s for fresh closed+live perp OHLCV & taker volume.

        Using /fapi/v1/klines instead of /fapi/v1/ticker/price keeps perp_bars advancing every
        minute with real p_volume/p_taker_buy_base (preventing feature freeze & perp_tbi=-1.0).
        """
        while not self.stop_event.is_set():
            try:
                async with self._http() as cli:
                    LOG.info("Connected BinancePerp REST klines (1m, 2s poll)")
                    while not self.stop_event.is_set():
                        ts_fallback = int(time.time() * 1000)
                        for sym in SYMBOLS_BINANCE:
                            r = await cli.get(
                                BINANCE_PERP_KLINES,
                                params={"symbol": sym, "interval": "1m", "limit": 2},
                            )
                            r.raise_for_status()
                            rows = r.json()
                            if not isinstance(rows, list) or not rows:
                                continue
                            self.feed.ingest_kline_rows(sym, True, rows)
                            last_row = rows[-1]
                            price = float(last_row[4])
                            if price > 0.0 and math.isfinite(price):
                                self.feed.last_perp[sym] = price
                                self.feed.perp_msg_count += 1
                                ts_ms = int(time.time() * 1000) or ts_fallback
                                self.series.record_perp(sym, price, ts_ms)
                        await asyncio.sleep(2.0)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("BinancePerp REST reconnect (%s)", exc)
                await asyncio.sleep(2.0)

    async def _run_clob_ws(self) -> None:
        while not self.stop_event.is_set():
            toks = sorted(
                {t for w in self.windows.values() for t in (w.yes_token_id, w.no_token_id)}
            )
            if not toks:
                await asyncio.sleep(1.0)
                continue
            self.ws_resub_event.clear()
            try:
                async with websockets.connect(
                    CLOB_WS_URL,
                    proxy=self.proxy,
                    ping_interval=None,
                    open_timeout=12,
                    max_queue=None,
                ) as ws:
                    await ws.send(json.dumps({"assets_ids": toks, "type": "market"}))
                    tok_set = frozenset(toks)
                    LOG.info("Subscribed CLOB WS for %d tokens", len(toks))
                    last_data = time.monotonic()

                    async def _guard() -> None:
                        last_ping = time.monotonic()
                        while not self.stop_event.is_set() and not self.ws_resub_event.is_set():
                            await asyncio.sleep(2.0)
                            now_m = time.monotonic()
                            if now_m - last_data >= 30.0:
                                LOG.warning("CLOB WS silent 30s, reconnecting")
                                break
                            if now_m - last_ping >= 10.0:
                                try:
                                    await ws.send("PING")
                                except Exception:
                                    break
                                last_ping = now_m
                        try:
                            await ws.close()
                        except Exception:
                            pass

                    guard_task = asyncio.create_task(_guard())
                    try:
                        frame_n = 0
                        async for raw in ws:
                            if self.stop_event.is_set() or self.ws_resub_event.is_set():
                                break
                            if not raw:
                                continue
                            last_data = time.monotonic()
                            if raw == "PONG":
                                continue
                            if isinstance(raw, bytes):
                                if b"price_change" not in raw and b"book" not in raw:
                                    continue
                            elif "price_change" not in raw and "book" not in raw:
                                continue
                            payload = json.loads(raw)
                            items = payload if isinstance(payload, list) else [payload]
                            now_ts = time.time()
                            for item in items:
                                if not isinstance(item, dict):
                                    continue
                                ev_type = item.get("event_type")
                                if ev_type == "book":
                                    aid = str(item.get("asset_id") or "")
                                    if aid and aid in tok_set:
                                        lad = self.books.setdefault(aid, OrderbookLadder())
                                        lad.set_full(
                                            item.get("bids") or [],
                                            item.get("asks") or [],
                                            now_ts,
                                        )
                                        self.feed.clob_msg_count += 1
                                elif ev_type == "price_change":
                                    for ch in item.get("price_changes") or []:
                                        aid = str(ch.get("asset_id") or "")
                                        if aid and aid in tok_set:
                                            lad = self.books.setdefault(aid, OrderbookLadder())
                                            bb_r = ch.get("best_bid")
                                            ba_r = ch.get("best_ask")
                                            lad.apply_delta(
                                                str(ch.get("side") or ""),
                                                float(ch["price"]),
                                                float(ch["size"]),
                                                float(bb_r) if bb_r else None,
                                                float(ba_r) if ba_r else None,
                                                now_ts,
                                            )
                                            self.feed.clob_msg_count += 1
                            frame_n += 1
                            if frame_n & 127 == 0:
                                await asyncio.sleep(0)
                    finally:
                        guard_task.cancel()
                        try:
                            await guard_task
                        except asyncio.CancelledError:
                            pass
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("CLOB WS reconnect (%r)", exc)
                await asyncio.sleep(2.0)

    async def _run_rtds_ws(self) -> None:
        sub_msg = json.dumps(
            {
                "action": "subscribe",
                "subscriptions": [{"topic": "crypto_prices_chainlink", "type": "*"}],
            }
        )
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    RTDS_WS_URL,
                    proxy=self.proxy,
                    ping_interval=None,
                    open_timeout=12,
                    max_queue=256,
                ) as ws:
                    await ws.send(sub_msg)
                    LOG.info("Connected Polymarket RTDS Chainlink WS")
                    last_ping = time.monotonic()
                    last_data = time.monotonic()
                    while not self.stop_event.is_set():
                        now_mono = time.monotonic()
                        if now_mono - last_data >= 25.0:
                            LOG.warning("RTDS Chainlink WS silent 25s, reconnecting")
                            break
                        if now_mono - last_ping >= 10.0:
                            await ws.send("PING")
                            last_ping = now_mono
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        if not isinstance(raw, str) or not raw or raw == "PONG":
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if msg.get("topic") != "crypto_prices_chainlink":
                            continue
                        payload = msg.get("payload")
                        if not isinstance(payload, dict):
                            continue
                        sym_short = CL_SYM_MAP.get(str(payload.get("symbol") or "").lower())
                        if not sym_short:
                            continue
                        val = float(payload.get("value") or 0.0)
                        received = time.time()
                        feed_ms = int(payload.get("timestamp") or int(received * 1000))
                        self.series.record_chainlink(sym_short, feed_ms, val, received)
                        self.feed.ingest_chainlink(sym_short, feed_ms, val, received)
                        last_data = time.monotonic()
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("RTDS Chainlink WS reconnect (%r)", exc)
                await asyncio.sleep(2.0)

    async def _run_coinbase_ws(self) -> None:
        """Stream Coinbase Exchange public spot ticker (BTC/ETH/SOL) for cross-exchange lead-lag."""
        sub_msg = json.dumps(
            {
                "type": "subscribe",
                "product_ids": list(COINBASE_PRODUCTS),
                "channels": ["ticker"],
            }
        )
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    COINBASE_WS_URL,
                    proxy=self.proxy,
                    ping_interval=20,
                    ping_timeout=10,
                    open_timeout=12,
                    max_queue=1024,
                ) as ws:
                    await ws.send(sub_msg)
                    LOG.info("Connected Coinbase Spot WS (%s)", ",".join(COINBASE_PRODUCTS))
                    last_data = time.monotonic()
                    while not self.stop_event.is_set():
                        if time.monotonic() - last_data >= 30.0:
                            LOG.warning("Coinbase Spot WS silent 30s, reconnecting")
                            break
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        if not isinstance(raw, str) or not raw:
                            continue
                        last_data = time.monotonic()
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if msg.get("type") != "ticker":
                            continue
                        sym_short = COINBASE_SYM_MAP.get(str(msg.get("product_id") or ""))
                        if not sym_short:
                            continue
                        px_raw = msg.get("price")
                        if px_raw is None:
                            continue
                        self.feed.ingest_coinbase(sym_short, float(px_raw), time.time())
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("Coinbase Spot WS reconnect (%r)", exc)
                await asyncio.sleep(3.0)

    @staticmethod
    def _extract_gamma_meta_float(
        ev: dict[str, Any], mkt: dict[str, Any], key: str
    ) -> float | None:
        meta = ev.get("eventMetadata") or mkt.get("eventMetadata")
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = None
        if isinstance(meta, dict) and meta.get(key) is not None:
            try:
                val = float(meta[key])
                if val > 0.0 and math.isfinite(val):
                    return val
            except (TypeError, ValueError):
                pass
        return None

    @classmethod
    def _extract_gamma_ptb(cls, ev: dict[str, Any], mkt: dict[str, Any]) -> float | None:
        return cls._extract_gamma_meta_float(ev, mkt, "priceToBeat")

    @classmethod
    def _extract_gamma_fin(cls, ev: dict[str, Any], mkt: dict[str, Any]) -> float | None:
        return cls._extract_gamma_meta_float(ev, mkt, "finalPrice")

    async def _fetch_gamma_ptb_or_prev_fin(
        self, cli: httpx.AsyncClient, slug: str, sym: str, h_min: int, start_ep: int
    ) -> float | None:
        r = await cli.get(f"{GAMMA_URL}/events", params={"slug": slug})
        evs = r.json()
        if evs:
            mkts = evs[0].get("markets") or []
            ptb = self._extract_gamma_ptb(evs[0], mkts[0] if mkts else {})
            if ptb is not None:
                return ptb
        prev_slugs = [f"{sym.lower()}-updown-{h_min}m-{start_ep - h_min * 60}"]
        if h_min == 15:
            prev_slugs.append(f"{sym.lower()}-updown-5m-{start_ep - 300}")
        for pslug in prev_slugs:
            try:
                rp = await cli.get(f"{GAMMA_URL}/events", params={"slug": pslug})
                pevs = rp.json()
                if pevs:
                    pmkts = pevs[0].get("markets") or []
                    fin = self._extract_gamma_fin(pevs[0], pmkts[0] if pmkts else {})
                    if fin is not None:
                        return fin
            except Exception:
                pass
        return None

    async def _discover_and_sync_books(self, cli: httpx.AsyncClient) -> None:
        changed_tokens = False
        now = int(time.time())
        now_f = time.time()
        self._refresh_strategies()
        portfolio_markets = {
            spec.market for spec in self.catalog.portfolio_specs() if spec.enabled
        }
        for sym, h_min in self.catalog.all_markets(enabled_only=True):
            if (sym, h_min) not in portfolio_markets and not self._ensure_bundle(sym, h_min):
                continue
            period = h_min * 60
            start_ep = (now // period) * period
            end_ep = start_ep + period
            slug = f"{sym.lower()}-updown-{h_min}m-{start_ep}"
            cur = self.windows.get((sym, h_min))
            if cur is None or cur.slug != slug:
                try:
                    r = await cli.get(f"{GAMMA_URL}/events", params={"slug": slug})
                    evs = r.json()
                    if evs:
                        mkts = evs[0].get("markets") or []
                        if mkts:
                            m = mkts[0]
                            toks = json.loads(m.get("clobTokenIds") or "[]")
                            if len(toks) >= 2:
                                sched = m.get("feeSchedule")
                                if isinstance(sched, str):
                                    try:
                                        sched = json.loads(sched)
                                    except json.JSONDecodeError:
                                        sched = None
                                if isinstance(sched, dict) and "rate" in sched:
                                    fee_rate = float(sched["rate"])
                                else:
                                    fee_rate = 0.05 if sym == "BTC" else 0.01
                                condition_id = str(m.get("conditionId") or "")
                                try:
                                    min_shares = float(m.get("orderMinSize") or 5.0)
                                except (TypeError, ValueError):
                                    min_shares = 5.0
                                try:
                                    tick_size = float(m.get("orderPriceMinTickSize") or 0.01)
                                except (TypeError, ValueError):
                                    tick_size = 0.01
                                ptb = self._extract_gamma_ptb(evs[0], m)
                                if ptb is not None:
                                    s_open, o_src = ptb, "gamma_ptb"
                                else:
                                    s_open, o_src = self.feed.get_oracle_open_price(sym, start_ep)
                                w = ActiveWindow(
                                    slug=slug,
                                    symbol=sym,
                                    horizon_min=h_min,
                                    start_epoch=start_ep,
                                    end_epoch=end_ep,
                                    yes_token_id=str(toks[0]),
                                    no_token_id=str(toks[1]),
                                    condition_id=condition_id,
                                    min_shares=min_shares,
                                    tick_size=tick_size,
                                    taker_fee_rate=fee_rate,
                                    spot_open=s_open,
                                    open_source=o_src,
                                    last_ptb_check_ts=now_f,
                                )
                                # Rehydrate per-window fill counts & open positions on restart
                                m_hist = self.con.execute(
                                    "SELECT id, side, limit_px, fill_shares, done_ts, "
                                    "exit_triggered FROM maker_orders "
                                    "WHERE slug=? AND status='FILLED' ORDER BY id",
                                    (slug,),
                                ).fetchall()
                                if m_hist:
                                    w.maker_fills_count = len(m_hist)
                                    w.maker_last_fill_side = str(m_hist[-1][1])
                                    w.maker_last_fill_px = float(m_hist[-1][2])
                                    for mid_r, m_side, m_lim, m_sh, m_ts, m_ex in reversed(m_hist):
                                        if not m_ex and m_sh is not None:
                                            w.open_maker_id = int(mid_r)
                                            w.open_maker_side = str(m_side)
                                            w.open_maker_shares = float(m_sh)
                                            w.open_maker_cost_px = float(m_lim)
                                            w.open_maker_fill_ts = float(m_ts or now_f)
                                            break
                                t_hist = self.con.execute(
                                    "SELECT id, side, fill_shares, fill_cost_usd, fill_ts, "
                                    "exit_triggered, exit_reason FROM taker_trades "
                                    "WHERE slug=? ORDER BY id",
                                    (slug,),
                                ).fetchall()
                                w.taker_entries_count = len(t_hist)
                                w.taker_stopped_out = any(r[6] == "止损" for r in t_hist)
                                for tid_r, t_side, t_sh, t_cost, t_ts, t_ex, _ in reversed(t_hist):
                                    if not t_ex and t_sh and t_cost:
                                        w.open_taker_id = int(tid_r)
                                        w.open_taker_side = str(t_side)
                                        w.open_taker_shares = float(t_sh)
                                        w.open_taker_cost_px = float(t_cost) / float(t_sh)
                                        w.open_taker_fill_ts = float(t_ts or now_f)
                                        break

                                self.windows[(sym, h_min)] = w
                                self.series.record_window_open(
                                    slug=w.slug,
                                    symbol=w.symbol,
                                    horizon_min=w.horizon_min,
                                    start_epoch=w.start_epoch,
                                    end_epoch=w.end_epoch,
                                    spot_open=w.spot_open,
                                    open_source=w.open_source,
                                )
                                changed_tokens = True
                                self.con.execute(
                                    """
                                    INSERT OR IGNORE INTO windows(
                                        slug, symbol, horizon_min, start_epoch, end_epoch,
                                        yes_token_id, no_token_id, taker_fee_rate,
                                        spot_open, open_source, first_seen_at
                                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
                                    """,
                                    (
                                        w.slug,
                                        w.symbol,
                                        w.horizon_min,
                                        w.start_epoch,
                                        w.end_epoch,
                                        w.yes_token_id,
                                        w.no_token_id,
                                        w.taker_fee_rate,
                                        w.spot_open,
                                        w.open_source,
                                        datetime.now(UTC).isoformat(),
                                    ),
                                )
                                self.con.commit()
                                LOG.info(
                                    "Discovered window %s | open=%.2f (%s) fee=%.2f%%",
                                    slug,
                                    s_open or 0.0,
                                    o_src,
                                    fee_rate * 100,
                                )
                except Exception as exc:
                    LOG.debug("Window discover failed %s: %s", slug, exc)

        # Upgrade window open price monotonically toward Gamma priceToBeat / Chainlink TWAP60
        for w in self.windows.values():
            if w.open_source != "gamma_ptb" and (now_f - w.last_ptb_check_ts) >= 15.0:
                w.last_ptb_check_ts = now_f
                try:
                    ptb = await self._fetch_gamma_ptb_or_prev_fin(
                        cli, w.slug, w.symbol, w.horizon_min, w.start_epoch
                    )
                    if ptb is not None:
                        w.spot_open = ptb
                        w.open_source = "gamma_ptb"
                        self.series.record_window_open(
                            slug=w.slug,
                            symbol=w.symbol,
                            horizon_min=w.horizon_min,
                            start_epoch=w.start_epoch,
                            end_epoch=w.end_epoch,
                            spot_open=w.spot_open,
                            open_source=w.open_source,
                        )
                        self.con.execute(
                            "UPDATE windows SET spot_open=?, open_source=? WHERE slug=?",
                            (ptb, "gamma_ptb", w.slug),
                        )
                        self.con.commit()
                        LOG.info("Upgraded %s open -> Gamma priceToBeat %.2f", w.slug, ptb)
                        continue
                except Exception:
                    pass
            cur_rank = _OPEN_SRC_RANK.get(w.open_source, 0)
            if cur_rank < _OPEN_SRC_RANK["gamma_ptb"]:
                so, src = self.feed.get_oracle_open_price(w.symbol, w.start_epoch)
                new_rank = _OPEN_SRC_RANK.get(src, 0)
                if so is not None and (w.spot_open is None or new_rank > cur_rank):
                    w.spot_open = so
                    w.open_source = src
                    self.series.record_window_open(
                        slug=w.slug,
                        symbol=w.symbol,
                        horizon_min=w.horizon_min,
                        start_epoch=w.start_epoch,
                        end_epoch=w.end_epoch,
                        spot_open=w.spot_open,
                        open_source=w.open_source,
                    )
                    self.con.execute(
                        "UPDATE windows SET spot_open=?, open_source=? WHERE slug=?",
                        (so, src, w.slug),
                    )
                    self.con.commit()
                    LOG.info("Upgraded %s open -> %.2f (%s)", w.slug, so, src)

        if changed_tokens:
            active_toks = {
                t for w in self.windows.values() for t in (w.yes_token_id, w.no_token_id)
            }
            for mo in self.maker_live.values():
                tok_m = str(mo.get("token_id") or "")
                if tok_m:
                    active_toks.add(tok_m)
            for stale_aid in [aid for aid in self.books if aid not in active_toks]:
                self.books.pop(stale_aid, None)
            self.ws_resub_event.set()

        # Batch sync full orderbook ladders from CLOB /books every call (~2-3s)
        toks_req = [
            {"token_id": t} for w in self.windows.values() for t in (w.yes_token_id, w.no_token_id)
        ]
        if toks_req:
            try:
                rb = await cli.post(f"{CLOB_URL}/books", json=toks_req)
                if rb.status_code == 200:
                    now_ts = time.time()
                    for bk in rb.json():
                        aid = str(bk.get("asset_id") or "")
                        if aid:
                            lad = self.books.setdefault(aid, OrderbookLadder())
                            lad.set_full(bk.get("bids") or [], bk.get("asks") or [], now_ts)
                    await asyncio.sleep(0)
            except Exception as exc:
                LOG.debug("CLOB /books sync failed: %s", exc)

    def _live_tg_summary(self) -> dict[str, Any] | None:
        """Real ledger snapshot for Telegram; never combined with paper PnL."""
        if self.live is None:
            return None
        summary = dict(self.live.executor.ledger.summary())
        summary["collateral_usdc"] = self.live.executor.collateral_usdc
        return summary

    def _v3_tg_stats(
        self, since_epoch: float | None = None
    ) -> tuple[tuple[int, int, float, float], tuple[int, int, float, dict[str, float]]]:
        window_sql = ""
        taker_params: list[Any] = [self.run_tag]
        maker_params: list[Any] = [self.run_tag]
        if since_epoch is not None:
            window_sql = " AND slug IN (SELECT slug FROM windows WHERE end_epoch >= ?)"
            taker_params.append(since_epoch)
            maker_params.append(since_epoch)
        t_row = self.con.execute(
            f"""
            SELECT
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(COALESCE(exit_pnl_usd, hold_pnl_usd)), 0.0),
                COALESCE(SUM(hold_pnl_usd), 0.0)
            FROM taker_trades
            WHERE run_tag=? AND settled=1{window_sql}
            """,
            taker_params,
        ).fetchone()
        m_row = self.con.execute(
            f"""
            SELECT
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(COALESCE(exit_pnl_usd, hold_pnl_usd)), 0.0)
            FROM maker_orders
            WHERE run_tag=? AND settled=1 AND status='FILLED'{window_sql}
            """,
            maker_params,
        ).fetchone()
        by_sym: dict[str, float] = {}
        for sym, h_min, pnl in self.con.execute(
            """
            SELECT symbol, horizon_min, COALESCE(SUM(COALESCE(exit_pnl_usd, hold_pnl_usd)), 0.0)
            FROM maker_orders
            WHERE run_tag=? AND settled=1 AND status='FILLED'
            GROUP BY symbol, horizon_min
            ORDER BY symbol, horizon_min DESC
            """,
            (self.run_tag,),
        ).fetchall():
            by_sym[f"{sym} {h_min}m"] = float(pnl or 0.0)
        return (
            (
                int(t_row[0] or 0),
                int(t_row[1] or 0),
                float(t_row[2] or 0.0),
                float(t_row[3] or 0.0),
            ),
            (int(m_row[0] or 0), int(m_row[1] or 0), float(m_row[2] or 0.0), by_sym),
        )

    async def _settle_windows(self, cli: httpx.AsyncClient) -> None:
        now_ep = int(time.time())
        rows = self.con.execute(
            "SELECT slug, symbol, horizon_min, start_epoch, end_epoch, taker_fee_rate "
            "FROM windows WHERE up_won IS NULL AND end_epoch <= ?",
            (now_ep - 10,),
        ).fetchall()
        for slug, sym, h_min, start_ep, end_ep, fee_rate in rows:
            try:
                r = await cli.get(f"{GAMMA_URL}/events", params={"slug": slug})
                evs = r.json()
                if not evs:
                    continue
                mkts = evs[0].get("markets") or []
                if not mkts:
                    continue
                m = mkts[0]
                if not m.get("closed"):
                    continue
                prices = json.loads(m.get("outcomePrices") or "[]")
                if len(prices) < 2:
                    continue
                p0, p1 = float(prices[0]), float(prices[1])
                if p0 >= 0.99 and p1 <= 0.01:
                    up_won = 1
                elif p1 >= 0.99 and p0 <= 0.01:
                    up_won = 0
                else:
                    continue
                s_end = self._extract_gamma_fin(evs[0], m)
                if s_end is None:
                    s_end = self.feed.get_oracle_open_price(sym, end_ep)[0]
                if s_end is None:
                    s_end = self.feed.get_window_open_price(f"{sym}USDT", end_ep)
                res_at = datetime.now(UTC).isoformat()
                self.series.record_resolve(slug, up_won, s_end)
                self.con.execute(
                    "UPDATE windows SET up_won=?, spot_end=?, resolved_at=? WHERE slug=?",
                    (up_won, s_end, res_at, slug),
                )

                # Settle Taker trades
                t_rows = self.con.execute(
                    "SELECT id, side, fill_shares, fill_cost_usd, exit_pnl_usd "
                    "FROM taker_trades WHERE slug=? AND settled=0",
                    (slug,),
                ).fetchall()
                t_win = 0
                t_loss = 0
                t_dyn_pnl = 0.0
                for tid, side, sh, cost, ex_pnl in t_rows:
                    if sh is not None and cost is not None:
                        won = (side == "UP" and up_won == 1) or (side == "DOWN" and up_won == 0)
                        hold_pnl = sh * (1.0 if won else 0.0) - cost
                    else:
                        hold_pnl = 0.0
                    eff_pnl = float(ex_pnl) if ex_pnl is not None else hold_pnl
                    t_dyn_pnl += eff_pnl
                    if eff_pnl > 0.0:
                        t_win += 1
                    else:
                        t_loss += 1
                    self.con.execute(
                        "UPDATE taker_trades SET up_won=?, hold_pnl_usd=?, settled=1 WHERE id=?",
                        (up_won, hold_pnl, tid),
                    )

                # Settle Maker orders
                m_rows = self.con.execute(
                    "SELECT id, side, status, fill_shares, notional_usd, exit_pnl_usd "
                    "FROM maker_orders WHERE slug=? AND settled=0",
                    (slug,),
                ).fetchall()
                m_fill_n = 0
                m_win = 0
                m_loss = 0
                m_pnl_tot = 0.0
                for mid, side, status, sh, notional, m_ex_pnl in m_rows:
                    hold_pnl = None
                    if status == "FILLED" and sh is not None:
                        won = (side == "UP" and up_won == 1) or (side == "DOWN" and up_won == 0)
                        hold_pnl = sh * (1.0 if won else 0.0) - notional
                        eff_m = float(m_ex_pnl) if m_ex_pnl is not None else hold_pnl
                        m_fill_n += 1
                        m_pnl_tot += eff_m
                        if eff_m > 0.0:
                            m_win += 1
                        else:
                            m_loss += 1
                    self.con.execute(
                        "UPDATE maker_orders SET up_won=?, hold_pnl_usd=?, settled=1 WHERE id=?",
                        (up_won, hold_pnl, mid),
                    )

                # Settle window-level forecasts (both traded and non-traded windows)
                f_rows = self.con.execute(
                    "SELECT run_tag, pred_side, ask_px "
                    "FROM window_forecasts WHERE slug=? AND settled=0",
                    (slug,),
                ).fetchall()
                for f_tag, f_side, f_ask in f_rows:
                    f_won = (f_side == "UP" and up_won == 1) or (f_side == "DOWN" and up_won == 0)
                    hypo_pnl = None
                    if f_ask is not None and 0.05 <= float(f_ask) <= 0.95:
                        px_f = float(f_ask)
                        fee_u = float(polymarket_fee(px_f, float(fee_rate or 0.0)))
                        sh_f = self.stake_usd / px_f
                        est_fee = sh_f * fee_u
                        hypo_pnl = (
                            round(sh_f - est_fee - self.stake_usd, 4)
                            if f_won
                            else round(-self.stake_usd - est_fee, 4)
                        )
                    self.con.execute(
                        "UPDATE window_forecasts SET up_won=?, pred_correct=?, "
                        "hypo_hold_pnl_usd=?, settled=1 WHERE slug=? AND run_tag=?",
                        (up_won, 1 if f_won else 0, hypo_pnl, slug, f_tag),
                    )

                # Settle pure-paper shadow fallback trades (e.g. hi-fav-15m)
                sh_rows = self.con.execute(
                    "SELECT id, side, fill_shares, fill_cost_usd "
                    "FROM shadow_trades WHERE slug=? AND settled=0",
                    (slug,),
                ).fetchall()
                for sh_id, sh_side, sh_shares, sh_cost in sh_rows:
                    if sh_shares is not None and sh_cost is not None:
                        sh_won = (sh_side == "UP" and up_won == 1) or (
                            sh_side == "DOWN" and up_won == 0
                        )
                        sh_pnl = float(sh_shares) * (1.0 if sh_won else 0.0) - float(sh_cost)
                    else:
                        sh_pnl = 0.0
                    self.con.execute(
                        "UPDATE shadow_trades SET up_won=?, hold_pnl_usd=?, settled=1 WHERE id=?",
                        (up_won, sh_pnl, sh_id),
                    )
                self.con.commit()
                outcome = "UP" if up_won == 1 else "DOWN"
                win_lbl = _fmt_win_bjt(sym, h_min, start_ep)
                strat_name = self._primary_strategy_name(sym, h_min)
                live_port_names = (
                    {s.name for s in self.catalog.portfolio_specs() if s.live}
                    if getattr(self, "portfolio_live", None) is not None
                    else set()
                )
                paper_port_pnls: dict[str, float] = {}
                if getattr(self, "portfolio_paper", None) is not None:
                    try:
                        paper_port_pnls = self.portfolio_paper.on_window_settled(
                            slug=slug,
                            up_won=(up_won == 1),
                            win_lbl=win_lbl,
                            settled_ts=time.time(),
                            suppress_strategies=live_port_names,
                        )
                    except Exception as exc:
                        LOG.warning("[PORTFOLIO PAPER SETTLE] %s failed: %s", slug, exc)
                live_settled_names: set[str] = set()
                if getattr(self, "portfolio_live", None) is not None:
                    try:
                        live_settled_names = await self.portfolio_live.on_window_settled(
                            slug=slug,
                            up_won=(up_won == 1),
                            win_lbl=win_lbl,
                            settled_ts=time.time(),
                            paper_pnls=paper_port_pnls,
                            condition_id=str(m.get("conditionId") or ""),
                        )
                    except Exception as exc:
                        LOG.warning("[PORTFOLIO LIVE SETTLE] %s failed: %s", slug, exc)
                if getattr(self, "portfolio_paper", None) is not None and live_port_names:
                    for s_name, paper_msg in self.portfolio_paper.pop_deferred_settle_msgs(
                        slug,
                        exclude_strategies=live_settled_names,
                    ):
                        skip_reason = (
                            self.portfolio_live.pop_skip_reason(s_name, slug)
                            if self.portfolio_live is not None
                            else None
                        ) or "实盘本窗未成交"
                        self.push.send(
                            f"{paper_msg}\n↪️ 实盘未成交({skip_reason})，已回退推送纸盘"
                        )
                round_pnl = t_dyn_pnl + m_pnl_tot
                live_settled_primary = False
                if self.live is not None:
                    try:
                        live_pnl = self.live.settle(slug, int(up_won))
                        if live_pnl is not None:
                            live_settled_primary = True
                            LOG.info("[LIVE SETTLE] %s pnl=%+.2f", slug, live_pnl)
                            self.push.send(
                                format_live_settle(
                                    window=win_lbl,
                                    outcome=outcome,
                                    pnl=live_pnl,
                                    summary=self._live_tg_summary() or {},
                                    strategy=self._strategy_label_by_name(strat_name),
                                    paper_pnl=round_pnl if (t_rows or m_fill_n) else None,
                                )
                            )
                    except Exception as exc:
                        LOG.warning("[LIVE SETTLE] %s failed: %s", slug, type(exc).__name__)
                LOG.info("Settled %s -> %s", slug, outcome)
                if (t_rows or m_fill_n) and not live_settled_primary:
                    (tw, tl, t_cum, _), (mw, ml, m_cum, _) = self._v3_tg_stats()
                    self.push.send(
                        format_settle(
                            window=win_lbl,
                            outcome=outcome,
                            round_pnl=round_pnl,
                            taker_w=t_win,
                            taker_l=t_loss,
                            taker_pnl=t_dyn_pnl,
                            taker_n=len(t_rows),
                            maker_w=m_win,
                            maker_l=m_loss,
                            maker_pnl=m_pnl_tot,
                            maker_n=m_fill_n,
                            cum_w=tw + mw,
                            cum_l=tl + ml,
                            cum_pnl=t_cum + m_cum,
                            strategy=self._strategy_label_by_name(strat_name),
                        )
                    )
            except Exception as exc:
                LOG.debug("Settle error %s: %s", slug, exc)
            await asyncio.sleep(0)

    async def _execute_delayed_taker_entry(
        self,
        w: ActiveWindow,
        side: str,
        token_id: str,
        p_mm: float,
        p_mod: float,
        ask_t0: float,
        ev_t0: float,
        secs_left: float,
        d_s5: float,
        b_tbi: float,
        stake_usd: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        stake = self.stake_usd if stake_usd is None else stake_usd
        trig_ts = time.time()
        try:
            await asyncio.sleep(1.2)
            spec_cur = (
                self.catalog.get(w.symbol, w.horizon_min)
                if getattr(self, "catalog", None) is not None
                else None
            )
            lo_fill = max(0.05, spec_cur.min_entry_price - 0.03) if spec_cur is not None else 0.22
            hi_fill = min(0.95, spec_cur.max_entry_price + 0.03) if spec_cur is not None else 0.78
            lad = self.books.get(token_id)
            vwap, _, spent = walk_asks_usd(lad.asks if lad else [], stake)
            min_fill = min(5.0, stake * 0.5)
            if vwap is None or spent < min_fill or not (lo_fill <= vwap <= hi_fill):
                LOG.info(
                    "[TAKER SKIP-1.2s] %s %s no depth/oob after 1.2s (vwap=%s spent=%.2f)",
                    w.slug,
                    side,
                    vwap,
                    spent,
                )
                if vwap is None or spent < min_fill:
                    self._note_no_order(w, f"{side} 1.2秒后深度不够（成交 {spent:.2f}）", 50)
                else:
                    self._note_no_order(
                        w,
                        (
                            f"{side} 1.2秒后价格 {vwap * 100:.1f}¢，"
                            f"不在 {lo_fill * 100:.0f}–{hi_fill * 100:.0f}¢"
                        ),
                        50,
                    )
                return
            fee_u = float(polymarket_fee(vwap, w.taker_fee_rate))
            cost_px = vwap + fee_u
            slip_c = (vwap - ask_t0) * 100.0
            if slip_c > 1.05:
                LOG.info(
                    "[TAKER SKIP-SLIPCAP] %s %s | ask=%.1fc->vwap=%.2fc slip=%+.2fc > +1.05c",
                    w.slug,
                    side,
                    ask_t0 * 100,
                    vwap * 100,
                    slip_c,
                )
                self._note_no_order(w, f"{side} 滑点 {slip_c:+.2f}¢ 超过 +1.05¢", 50)
                return
            fresh = self.latest_taker.get((w.symbol, w.horizon_min))
            if fresh is not None and fresh[0] != w.slug:
                self._note_no_order(w, f"{side} 确认后窗口已切换", 48)
                return
            if fresh is not None:
                p_mm_now = fresh[1] if side == "UP" else (1.0 - fresh[1])
                p_mod_now = fresh[2] if side == "UP" else (1.0 - fresh[2])
            else:
                p_mm_now, p_mod_now = p_mm, p_mod
            realized_ev = p_mod_now - cost_px
            if not math.isfinite(realized_ev) or realized_ev < 0.008:
                LOG.info(
                    "[TAKER SKIP-SLIP] %s %s | ask=%.1fc->vwap=%.2fc "
                    "p_mod=%.1fc->%.1fc real_EV=%+.2fc < +0.8c",
                    w.slug,
                    side,
                    ask_t0 * 100,
                    vwap * 100,
                    p_mod * 100,
                    p_mod_now * 100,
                    realized_ev * 100,
                )
                self._note_no_order(w, f"{side} 实现边际 {realized_ev * 100:+.1f}¢ < +0.8¢", 50)
                return
            peer = self._same_epoch_peer_conflict(w, side)
            if peer is not None:
                LOG.info(
                    "[TAKER SKIP-MUTEX] %s %s | 同周期已有 %s 同向持仓",
                    w.slug,
                    side,
                    peer,
                )
                self._note_no_order(w, f"{side} 同周期已有{peer}同向持仓", 50)
                return
            shares = spent / cost_px
            strat_name = self._primary_strategy_name(w.symbol, w.horizon_min)
            cur = self.con.execute(
                """
                INSERT INTO taker_trades(
                    slug, symbol, horizon_min, side, trigger_ts, secs_to_end_entry,
                    p_mm_entry, p_model_entry, ask_t0, ev_t0, fill_ts, fill_px_1200ms,
                    fill_shares, fill_cost_usd, slip_1200ms_c, eth_d_slope_5s, btc_tbi_15s,
                    run_tag, strategy_name, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    w.slug,
                    w.symbol,
                    w.horizon_min,
                    side,
                    trig_ts,
                    secs_left,
                    p_mm_now,
                    p_mod_now,
                    ask_t0,
                    ev_t0,
                    time.time(),
                    vwap,
                    shares,
                    spent,
                    slip_c,
                    d_s5,
                    b_tbi,
                    self.run_tag,
                    strat_name,
                    encode_extra(extra),
                ),
            )
            self.con.commit()
            w.taker_entries_count += 1
            w.open_taker_id = int(cur.lastrowid)
            w.open_taker_side = side
            w.open_taker_shares = shares
            w.open_taker_cost_px = cost_px
            w.open_taker_fill_ts = time.time()
            w.sig_ask = ask_t0
            w.sig_p = p_mod_now
            self._record_window_forecast(
                w,
                traded=True,
                forecast=Forecast(
                    side=side,
                    p_model=p_mod_now,
                    p_mm=p_mm_now,
                    alpha_tilt=(extra or {}).get("alpha_tilt"),
                    ask=vwap,
                    ev=realized_ev,
                ),
                secs_left=secs_left,
                passed=6,
                reason="",
                ts=trig_ts,
                extra=extra,
            )
            LOG.info(
                "[TAKER FILL 1.2s] %s %s | p_mod=%.1fc ask_t0=%.1fc -> fill=%.2fc "
                "(slip=%+.2fc) | sh=%.2f EV0=%+.2fc realEV=%+.2fc",
                w.slug,
                side,
                p_mod_now * 100,
                ask_t0 * 100,
                vwap * 100,
                slip_c,
                shares,
                ev_t0 * 100,
                realized_ev * 100,
            )
            win_lbl = _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch)
            live_note = await self._maybe_live_buy(
                w, side, vwap, ask_t0, extra, win_lbl, notify=False
            )
            strat_lbl = self._strategy_label_by_name(strat_name)
            if live_note is not None:
                avg_px = live_note.get("avg_fill_price")
                self.push.send(
                    format_live_fill(
                        win_lbl,
                        side,
                        executed=bool(live_note.get("executed")),
                        status=str(live_note.get("status") or ""),
                        filled_usdc=float(live_note.get("filled_usdc") or 0.0),
                        avg_px=float(avg_px) if avg_px is not None else None,
                        reason=str(live_note.get("reason") or ""),
                        strategy=strat_lbl,
                        paper_px=vwap,
                        paper_spent=spent,
                        p_model=p_mod_now,
                        ev_c=realized_ev * 100.0,
                        slip_c=slip_c,
                        secs_left=secs_left,
                    ),
                    extra,
                )
            else:
                self.push.send(
                    format_entry(
                        win_lbl,
                        side,
                        vwap,
                        spent,
                        p_mod_now,
                        realized_ev * 100.0,
                        slip_c,
                        secs_left,
                        strategy=strat_lbl,
                    ),
                    extra,
                )
        finally:
            w.pending_taker = False
            w.pending_taker_side = None

    async def _maybe_live_buy(
        self,
        w: ActiveWindow,
        side: str,
        vwap: float,
        ask_t0: float,
        extra: dict[str, Any] | None,
        win_lbl: str,
        *,
        notify: bool,
    ) -> dict[str, Any] | None:
        """Place one real FAK buy after the gates. A miss keeps the window open for another try."""
        if self.live is None or w.open_taker_id is None:
            return None
        spec = self.catalog.get(w.symbol, w.horizon_min)
        if spec is None or not live_entry_allowed(spec):
            return None
        # Pre-submit poison-drop guard: if the CLOB ask just plunged by > 2.5c relative
        # to signal ask_t0 (e.g. flash dump into our stale limit price), abort live entry
        # instead of catching a falling knife.
        tok_id = w.yes_token_id if side == "UP" else w.no_token_id
        books = getattr(self, "books", None)
        lad_now = books.get(tok_id) if isinstance(books, dict) else None
        live_ask_now = lad_now.best_ask if lad_now is not None else None
        if (
            live_ask_now is not None
            and math.isfinite(live_ask_now)
            and (live_ask_now - ask_t0) * 100.0 < -LIVE_POISON_DROP_C
        ):
            drop_c = (live_ask_now - ask_t0) * 100.0
            live_result: dict[str, Any] = {
                "executed": False,
                "status": "poison_drop",
                "reason": (
                    f"盘口瞬时反向跳空 {drop_c:+.1f}¢ "
                    f"(ask {ask_t0 * 100:.0f}¢→{live_ask_now * 100:.0f}¢，防接飞刀)"
                ),
            }
        else:
            try:
                live_result = await self.live.submit_entry(
                    slug=w.slug,
                    symbol=w.symbol,
                    side=side,
                    start_epoch=w.start_epoch,
                    end_epoch=w.end_epoch,
                    yes_token_id=w.yes_token_id,
                    no_token_id=w.no_token_id,
                    condition_id=w.condition_id,
                    fee_rate=w.taker_fee_rate,
                    min_shares=w.min_shares,
                    tick_size=w.tick_size,
                    vwap=vwap,
                    ask_t0=ask_t0,
                )
            except Exception as exc:
                LOG.warning("[LIVE ERROR] %s %s %s", w.slug, side, type(exc).__name__)
                live_result = {
                    "executed": False,
                    "status": "error",
                    "reason": type(exc).__name__,
                }
        note = public_live_result(live_result)
        existing: dict[str, Any] = {}
        prior = self.con.execute(
            "SELECT extra_json FROM taker_trades WHERE id=?",
            (w.open_taker_id,),
        ).fetchone()
        if prior and prior[0]:
            try:
                parsed = json.loads(prior[0])
            except (TypeError, ValueError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, dict):
                existing = parsed
        merged = merge_extra(existing, extra, {"live": note})
        self.con.execute(
            "UPDATE taker_trades SET extra_json=? WHERE id=?",
            (encode_extra(merged), w.open_taker_id),
        )
        self.con.commit()
        LOG.info(
            "[LIVE %s] %s %s | %s",
            str(note.get("status") or "").upper(),
            w.slug,
            side,
            str(note.get("reason") or note.get("order_id") or "")[:120],
        )
        filled = float(note.get("filled_usdc") or 0.0)
        avg_px = note.get("avg_fill_price")
        status = str(note.get("status") or "")
        reason = str(note.get("reason") or "")
        if note.get("executed"):
            w.live_retry = False
            w.live_last_reason = ""
        elif getattr(self, "live_retry_enabled", False) and live_retryable(status):
            w.live_retry = True
            w.live_attempts += 1
            w.live_last_reason = reason or status
            w.live_next_ts = time.time() + LIVE_RETRY_SEC
        else:
            w.live_retry = False
            w.live_last_reason = reason or status
        if notify:
            self.push.send(
                format_live_fill(
                    win_lbl,
                    side,
                    executed=bool(note.get("executed")),
                    status=status,
                    filled_usdc=filled,
                    avg_px=float(avg_px) if avg_px is not None else None,
                    reason=reason,
                    strategy=strategy_label(spec),
                )
            )
        return note

    async def _execute_delayed_taker_exit(
        self,
        w: ActiveWindow,
        trade_id: int,
        token_id: str,
        shares: float,
        cost_usd: float,
        reason_cn: str = "止盈",
    ) -> None:
        try:
            await asyncio.sleep(1.2)
            lad = self.books.get(token_id)
            bid_vwap, proceeds = walk_bids_usd(lad.bids if lad else [], shares)
            if bid_vwap is None or proceeds <= 0.0:
                return
            net_usd = proceeds * (
                1.0 - float(polymarket_fee(bid_vwap, w.taker_fee_rate)) / max(bid_vwap, 1e-6)
            )
            exit_pnl = net_usd - cost_usd
            self.con.execute(
                """
                UPDATE taker_trades
                SET exit_triggered=1, exit_ts=?, exit_px_1200ms=?, exit_net_usd=?,
                    exit_pnl_usd=?, exit_reason=?
                WHERE id=?
                """,
                (time.time(), bid_vwap, net_usd, exit_pnl, reason_cn, trade_id),
            )
            self.con.commit()
            side = w.open_taker_side if w.open_taker_id == trade_id else None
            if w.open_taker_id == trade_id:
                w.open_taker_id = None
                w.open_taker_side = None
                w.open_taker_fill_ts = 0.0
            w.last_trade_close_ts = time.time()
            if reason_cn == "止损":
                w.taker_stopped_out = True
            LOG.info(
                "[TAKER EXIT 1.2s] %s id=%d reason=%s | exit_bid=%.2fc net=$%.2f pnl=$%+.2f",
                w.slug,
                trade_id,
                reason_cn,
                bid_vwap * 100,
                net_usd,
                exit_pnl,
            )
            win_lbl = _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch)
            strat_lbl = self._primary_strategy_label(w.symbol, w.horizon_min)
            self.push.send(
                format_exit(
                    win_lbl, "吃单", side, reason_cn, exit_pnl, bid_vwap, strategy=strat_lbl
                )
            )
        finally:
            w.pending_taker = False
            w.pending_taker_side = None

    async def _execute_delayed_maker_exit(
        self,
        w: ActiveWindow,
        order_id: int,
        token_id: str,
        shares: float,
        cost_usd: float,
        reason_cn: str = "止盈",
    ) -> None:
        try:
            await asyncio.sleep(1.2)
            lad = self.books.get(token_id)
            bid_vwap, proceeds = walk_bids_usd(lad.bids if lad else [], shares)
            if bid_vwap is None or proceeds <= 0.0:
                return
            net_usd = proceeds * (
                1.0 - float(polymarket_fee(bid_vwap, w.taker_fee_rate)) / max(bid_vwap, 1e-6)
            )
            exit_pnl = net_usd - cost_usd
            self.con.execute(
                """
                UPDATE maker_orders
                SET exit_triggered=1, exit_ts=?, exit_px_1200ms=?, exit_net_usd=?,
                    exit_pnl_usd=?, exit_reason=?
                WHERE id=?
                """,
                (time.time(), bid_vwap, net_usd, exit_pnl, reason_cn, order_id),
            )
            self.con.commit()
            maker_side = w.open_maker_side if w.open_maker_id == order_id else None
            if w.open_maker_id == order_id:
                w.open_maker_id = None
                w.open_maker_side = None
                w.open_maker_fill_ts = 0.0
            LOG.info(
                "[MAKER EXIT 1.2s] %s id=%d reason=%s | exit_bid=%.2fc net=$%.2f pnl=$%+.2f",
                w.slug,
                order_id,
                reason_cn,
                bid_vwap * 100,
                net_usd,
                exit_pnl,
            )
            win_lbl = _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch)
            strat_lbl = self._primary_strategy_label(w.symbol, w.horizon_min)
            self.push.send(
                format_exit(
                    win_lbl,
                    "挂单",
                    maker_side,
                    reason_cn,
                    exit_pnl,
                    bid_vwap,
                    strategy=strat_lbl,
                )
            )
        finally:
            w.pending_maker_exit = False

    async def _record_maker_markout_10s(
        self, order_id: int, token_id: str, limit_px: float
    ) -> None:
        await asyncio.sleep(10.0)
        if self.stop_event.is_set():
            return
        lad = self.books.get(token_id)
        if not lad or lad.best_bid is None or lad.best_ask is None:
            return
        mid = 0.5 * (lad.best_bid + lad.best_ask)
        mo10_c = (mid - limit_px) * 100.0
        try:
            self.con.execute(
                "UPDATE maker_orders SET markout_10s_c=? WHERE id=?",
                (mo10_c, order_id),
            )
            self.con.commit()
        except Exception:
            pass

    def _update_open_makers(
        self,
        preds: dict[tuple[str, int], tuple[float, float, float, float]],
        sym_slopes: dict[str, float],
        now_sec: int,
    ) -> None:
        now = time.time()
        to_close: list[int] = []
        for mid, mo in list(self.maker_live.items()):
            w: ActiveWindow = mo["window"]
            lad = self.books.get(mo["token_id"])
            lim = mo["limit_px"]
            secs_left = w.end_epoch - now
            key = (w.symbol, w.horizon_min)
            p_side_now = None
            if key in preds:
                p_up = preds[key][3]
                p_side_now = p_up if mo["side"] == "UP" else (1.0 - p_up)

            ttl_s = 5.0 if w.horizon_min <= 5 else 8.0
            cutoff_s = 120.0 if w.horizon_min <= 5 else 240.0
            if now - mo["post_ts"] > ttl_s or secs_left < cutoff_s:
                self._finish_maker(mid, w, "CANCELLED", "TIMEOUT", None)
                to_close.append(mid)
                continue
            if p_side_now is not None and (p_side_now - lim) < 0.025:
                self._finish_maker(mid, w, "CANCELLED", "TOXIC_DECAY", None)
                to_close.append(mid)
                continue
            ret3 = self.feed.get_recent_return_bps(w.symbol, now_sec, 3)
            d_s5_sym = sym_slopes.get(w.symbol, 0.0)
            if (mo["side"] == "UP" and (ret3 <= -2.5 or d_s5_sym <= -0.35)) or (
                mo["side"] == "DOWN" and (ret3 >= 2.5 or d_s5_sym >= 0.35)
            ):
                self._finish_maker(mid, w, "CANCELLED", "TOXIC_IMPULSE", None)
                to_close.append(mid)
                continue
            if lad and lad.best_bid is not None and lad.best_bid >= lim + 0.02 - 1e-9:
                self._finish_maker(mid, w, "CANCELLED", "BOOK_DRIFT", None)
                to_close.append(mid)
                continue
            if lad and (
                (lad.best_ask is not None and lad.best_ask <= lim)
                or (lad.best_bid is not None and lad.best_bid < lim)
            ):
                stake = float(mo.get("stake_usd", self.stake_usd))
                sh = stake / lim
                self._finish_maker(mid, w, "FILLED", "CROSSED", sh)
                w.maker_fills_count += 1
                w.maker_last_fill_side = str(mo["side"])
                w.maker_last_fill_px = float(lim)
                w.open_maker_id = mid
                w.open_maker_side = str(mo["side"])
                w.open_maker_shares = sh
                w.open_maker_cost_px = float(lim)
                w.open_maker_fill_ts = now
                w.maker_exit_reason = None
                w.maker_exit_streak = 0
                try:
                    asyncio.get_running_loop().create_task(
                        self._record_maker_markout_10s(mid, str(mo["token_id"]), float(lim))
                    )
                except RuntimeError:
                    pass
                pm_val = p_side_now if p_side_now is not None else mo["p_mod"]
                ev_fill = pm_val - lim
                LOG.info(
                    "[MAKER FILL] %s %s @%.1fc (p_mod=%.1fc, win_fills=%d/%d)",
                    w.slug,
                    mo["side"],
                    lim * 100,
                    pm_val * 100,
                    w.maker_fills_count,
                    int(mo.get("max_fills", self.max_maker_fills)),
                )
                win_lbl = _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch)
                strat_name = str(
                    mo.get("strategy_name") or self._primary_strategy_name(w.symbol, w.horizon_min)
                )
                self.push.send(
                    format_maker_fill(
                        win_lbl,
                        str(mo["side"]),
                        lim,
                        stake,
                        ev_fill * 100.0,
                        strategy=self._strategy_label_by_name(strat_name),
                    ),
                    mo.get("extra"),
                )
                to_close.append(mid)
        for mid in to_close:
            self.maker_live.pop(mid, None)

    def _finish_maker(
        self, mid: int, w: ActiveWindow, status: str, reason: str, shares: float | None
    ) -> None:
        self.con.execute(
            "UPDATE maker_orders SET status=?, done_ts=?, "
            "cancel_reason=?, fill_shares=? WHERE id=?",
            (status, time.time(), reason, shares, mid),
        )
        self.con.commit()
        if w.pending_maker_id == mid:
            w.pending_maker_id = None
            w.last_maker_ts = time.time()
            if status == "CANCELLED" and reason in ("TIMEOUT", "BOOK_DRIFT"):
                w.last_maker_cooldown = 5.0
            elif status == "CANCELLED" and reason in ("TOXIC_DECAY", "TOXIC_IMPULSE"):
                w.last_maker_cooldown = 20.0
            else:
                w.last_maker_cooldown = 15.0

    @staticmethod
    def _compute_pair_features(
        btc_df: pd.DataFrame, eth_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v_btc, a_btc = compute_asset_feature_frame(btc_df, eth_df)
        v_eth, a_eth = compute_asset_feature_frame(eth_df, btc_df)
        return v_btc, a_btc, v_eth, a_eth

    @staticmethod
    def _compute_all_features(
        frames: dict[str, pd.DataFrame],
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        btc_df = frames["BTC"]
        eth_df = frames["ETH"]
        be_idx = btc_df.index.intersection(eth_df.index)
        if len(be_idx) >= 300:
            btc_aligned = btc_df.loc[be_idx]
            eth_aligned = eth_df.loc[be_idx]
        else:
            btc_aligned, eth_aligned = btc_df, eth_df
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {
            "BTC": compute_asset_feature_frame(btc_aligned, eth_aligned),
            "ETH": compute_asset_feature_frame(eth_aligned, btc_aligned),
        }
        if "SOL" in frames:
            sol_df = frames["SOL"]
            idx = sol_df.index.intersection(btc_df.index)
            if len(idx) >= 300:
                out["SOL"] = compute_asset_feature_frame(sol_df.loc[idx], btc_df.loc[idx])
        return out

    def _confirm(
        self, previous: str | None, streak: int, key: str | None
    ) -> tuple[str | None, int, bool]:
        if key is None:
            return None, 0, False
        if previous == key:
            streak += 1
        else:
            previous = key
            streak = 1
        return previous, streak, streak >= 2

    def _note_no_order(self, w: ActiveWindow, reason: str, rank: int) -> None:
        """Keep the block closest to an order. A later weaker gate does not replace it."""
        if w.taker_entries_count > 0 or not reason:
            return
        if rank >= w.no_order_rank:
            w.no_order_rank = rank
            w.no_order_reason = reason

    def _note_forecast(
        self,
        w: ActiveWindow,
        forecast: Forecast | None,
        *,
        rank: int,
        passed: int,
        secs_left: float,
        ts: float,
    ) -> None:
        """Keep the strongest directional prediction seen before any order fills."""
        if w.taker_entries_count > 0 or forecast is None:
            return
        cur = w.best_forecast
        better = cur is None or rank > w.best_forecast_rank
        if not better and cur is not None and rank == w.best_forecast_rank:
            if forecast.ev is not None and cur.ev is not None:
                better = forecast.ev > cur.ev
            elif forecast.ev is not None and cur.ev is None:
                better = True
            else:
                better = forecast.p_model > cur.p_model
        if better:
            w.best_forecast = forecast
            w.best_forecast_rank = rank
            w.best_forecast_passed = passed
            w.best_forecast_secs_left = secs_left
            w.best_forecast_ts = ts

    def _record_window_forecast(
        self,
        w: ActiveWindow,
        *,
        traded: bool,
        forecast: Forecast | None,
        secs_left: float,
        passed: int,
        reason: str,
        ts: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Persist one structured prediction row per (slug, run_tag) for iterative research."""
        if forecast is None or not hasattr(self, "con"):
            return
        run_tag = getattr(self, "run_tag", RUN_TAG)
        self.con.execute(
            """
            INSERT INTO window_forecasts(
                slug, run_tag, symbol, horizon_min, traded, pred_side,
                p_mm, p_model, alpha_tilt, ask_px, ev, secs_to_end,
                gates_passed, block_reason, recorded_ts, extra_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(slug, run_tag) DO UPDATE SET
                traded=excluded.traded,
                pred_side=excluded.pred_side,
                p_mm=excluded.p_mm,
                p_model=excluded.p_model,
                alpha_tilt=excluded.alpha_tilt,
                ask_px=excluded.ask_px,
                ev=excluded.ev,
                secs_to_end=excluded.secs_to_end,
                gates_passed=excluded.gates_passed,
                block_reason=excluded.block_reason,
                recorded_ts=excluded.recorded_ts,
                extra_json=excluded.extra_json
            """,
            (
                w.slug,
                run_tag,
                w.symbol,
                w.horizon_min,
                1 if traded else 0,
                forecast.side,
                forecast.p_mm,
                forecast.p_model,
                forecast.alpha_tilt,
                forecast.ask,
                forecast.ev,
                secs_left,
                passed,
                reason or None,
                ts,
                encode_extra(extra),
            ),
        )
        self.con.commit()
        w.forecast_saved = True

    def _maybe_push_no_order(self, spec: StrategySpec, w: ActiveWindow) -> None:
        """Persist forecast+reason for every finished window; push Telegram for 15m."""
        if w.no_order_pushed or not spec.enabled or not spec.taker:
            return
        if w.end_epoch - time.time() > 20.0:
            return
        if w.pending_taker:
            return
        w.no_order_pushed = True
        if w.taker_entries_count > 0:
            return
        reason = w.no_order_reason
        if not reason and (time.time() - self.start_ts) < 90.0:
            reason = "进程刚启动，这窗没赶上"
        if not reason:
            reason = "进场窗口内没有形成信号"
        self._record_window_forecast(
            w,
            traded=False,
            forecast=w.best_forecast,
            secs_left=w.best_forecast_secs_left,
            passed=w.best_forecast_passed,
            reason=reason,
            ts=w.best_forecast_ts or time.time(),
        )
        notifications = getattr(getattr(self, "catalog", None), "notifications", None)
        no_order_enabled = getattr(notifications, "no_order", True)
        if w.horizon_min == 15 and no_order_enabled:
            self.push.send(
                format_no_order(
                    _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch),
                    reason,
                    w.best_forecast,
                    strategy=strategy_label(spec),
                )
            )
        fc = w.best_forecast
        if fc is not None:
            LOG.info(
                "[NO ORDER] %s | pred=%s %.1f%% (mm=%.1f%% tilt=%+.1fc ask=%s ev=%s) | %s",
                w.slug,
                fc.side,
                fc.p_model * 100,
                fc.p_mm * 100,
                (fc.alpha_tilt or 0.0) * 100,
                f"{fc.ask * 100:.0f}c" if fc.ask is not None else "-",
                f"{fc.ev * 100:+.1f}c" if fc.ev is not None else "-",
                reason,
            )
        else:
            LOG.info("[NO ORDER] %s | %s", w.slug, reason)

    def _stop_live_retry(self, w: ActiveWindow, why: str) -> None:
        if w.live_stop_pushed or w.open_taker_side is None:
            w.live_retry = False
            return
        w.live_stop_pushed = True
        w.live_retry = False
        reason = w.live_last_reason or "未成交"
        self.push.send(
            format_live_fill(
                _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch),
                w.open_taker_side,
                executed=False,
                status="停止重试",
                reason=f"{why} · {reason}",
                strategy=self._primary_strategy_label(w.symbol, w.horizon_min),
            )
        )
        LOG.info("[LIVE STOP] %s | %s · %s", w.slug, why, reason)

    def _arm_live_retry_from_ledger(self, w: ActiveWindow) -> None:
        """After a restart, a confirmed miss is still open until the window ends.

        A reason already recorded in this process is final. That stops a balance
        or size reject from being armed again on the next tick just because the
        ledger still says ``rejected``.
        """
        if (
            w.live_retry
            or w.live_stop_pushed
            or w.live_last_reason
            or self.live is None
            or w.open_taker_side is None
            or w.open_taker_id is None
        ):
            return
        row = self.live.executor.ledger.get_order(w.slug)
        if row is None or row["status"] not in ("rejected", "accepted_no_fill"):
            return
        status = ""
        reason = ""
        paper = self.con.execute(
            "SELECT extra_json FROM taker_trades WHERE id=?",
            (w.open_taker_id,),
        ).fetchone()
        if paper and paper[0]:
            try:
                live = json.loads(paper[0]).get("live") or {}
            except (TypeError, ValueError, json.JSONDecodeError, AttributeError):
                live = {}
            if isinstance(live, dict):
                status = str(live.get("status") or "")
                reason = str(live.get("reason") or "")
        if status and not live_retryable(status):
            return
        w.live_retry = True
        w.live_last_reason = reason or "FAK盘口流动性/滑点未成交"
        if w.live_next_ts <= 0.0:
            w.live_next_ts = time.time()

    def _same_epoch_peer_conflict(self, w: ActiveWindow, side: str) -> str | None:
        """Prevent correlated same-direction double exposure across live BTC/ETH in one window.

        Paper-only strategies stay completely unrestricted so every paper strategy simulates
        independent counterfactual orders across all symbols and hours.
        """
        catalog = getattr(self, "catalog", None)
        if catalog is not None:
            my_spec = catalog.get(w.symbol, w.horizon_min)
            if my_spec is not None and not my_spec.live:
                return None
        for other in getattr(self, "windows", {}).values():
            if other.slug == w.slug:
                continue
            if other.horizon_min != w.horizon_min or other.start_epoch != w.start_epoch:
                continue
            if catalog is not None:
                o_spec = catalog.get(other.symbol, other.horizon_min)
                if o_spec is not None and not o_spec.live:
                    continue
            if other.open_taker_side == side or (
                other.pending_taker and other.pending_taker_side == side
            ):
                return other.symbol
        return None

    def _schedule_live_retry(self, spec: StrategySpec, w: ActiveWindow, now_ts: float) -> None:
        if not getattr(self, "live_retry_enabled", False):
            return
        if self.live is None or not live_entry_allowed(spec) or w.live_pending or w.pending_taker:
            return
        if w.open_taker_id is None or w.open_taker_side is None:
            return
        secs_left = w.end_epoch - now_ts
        self._arm_live_retry_from_ledger(w)
        if not w.live_retry:
            return
        if secs_left < LIVE_RETRY_MIN_LEFT:
            self._stop_live_retry(w, "剩余不到 60秒")
            return
        if now_ts + 1e-9 < w.live_next_ts:
            return
        w.live_next_ts = now_ts + LIVE_RETRY_SEC
        w.live_pending = True
        asyncio.create_task(self._retry_live_buy(w))

    async def _retry_live_buy(self, w: ActiveWindow) -> None:
        """Same 1.2s gates, priced off the ask at this attempt, same side as the paper fill."""
        side = w.open_taker_side or ""
        try:
            token_id = w.yes_token_id if side == "UP" else w.no_token_id
            lad0 = self.books.get(token_id)
            ask_t0 = lad0.best_ask if lad0 is not None else None
            if ask_t0 is None:
                w.live_last_reason = f"{side} 没有卖价"
                return
            await asyncio.sleep(1.2)
            if w.end_epoch - time.time() < LIVE_RETRY_MIN_LEFT:
                self._stop_live_retry(w, "剩余不到 60秒")
                return
            spec = self.catalog.get(w.symbol, w.horizon_min)
            stake = spec.stake_usd if spec is not None else self.stake_usd
            lad = self.books.get(token_id)
            vwap, _, spent = walk_asks_usd(lad.asks if lad else [], stake)
            min_fill = min(5.0, stake * 0.5)
            if vwap is None or spent < min_fill or not (0.22 <= vwap <= 0.78):
                w.live_last_reason = (
                    f"{side} 1.2秒后深度不够（成交 {spent:.2f}）"
                    if vwap is None or spent < min_fill
                    else f"{side} 1.2秒后价格 {vwap * 100:.1f}¢，不在 22–78¢"
                )
                LOG.info("[LIVE RETRY SKIP] %s | %s", w.slug, w.live_last_reason)
                return
            slip_c = (vwap - ask_t0) * 100.0
            if slip_c > 1.05:
                w.live_last_reason = f"{side} 滑点 {slip_c:+.2f}¢ 超过 +1.05¢"
                LOG.info("[LIVE RETRY SKIP] %s | %s", w.slug, w.live_last_reason)
                return
            drift = None if w.sig_ask is None else (vwap - w.sig_ask) * 100.0
            if drift is not None and drift > REQUOTE_DRIFT_CAP_C:
                w.live_last_reason = (
                    f"{side} 行情已走 {drift:+.2f}c"
                    f"（{w.sig_ask * 100:.1f}c -> {vwap * 100:.1f}c，上限 +{REQUOTE_DRIFT_CAP_C:.1f}c）"
                )
                LOG.info("[LIVE RETRY SKIP] %s | %s", w.slug, w.live_last_reason)
                return
            fresh = self.latest_taker.get((w.symbol, w.horizon_min))
            if fresh is None or fresh[0] != w.slug:
                w.live_last_reason = f"{side} 模型还没更新"
                return
            p_mod_now = fresh[2] if side == "UP" else (1.0 - fresh[2])
            cost_px = vwap + float(polymarket_fee(vwap, w.taker_fee_rate))
            # p_model mirrors the price, so a re-quote 20-45s late can always find a model
            # that agrees with the new high. Anchor the edge on what we saw when the signal
            # fired, not only on what the model now says about the moved price.
            anchors = [p_mod_now] if w.sig_p is None else [min(p_mod_now, w.sig_p)]
            realized_ev = min(anchors) - cost_px
            if not math.isfinite(realized_ev) or realized_ev < 0.008:
                w.live_last_reason = f"{side} 实现边际 {realized_ev * 100:+.1f}¢ < +0.8¢"
                LOG.info("[LIVE RETRY SKIP] %s | %s", w.slug, w.live_last_reason)
                return
            LOG.info(
                "[LIVE RETRY] %s %s | ask=%.1fc vwap=%.2fc realEV=%+.2fc attempt=%d",
                w.slug,
                side,
                ask_t0 * 100,
                vwap * 100,
                realized_ev * 100,
                w.live_attempts + 1,
            )
            win_lbl = _fmt_win_bjt(w.symbol, w.horizon_min, w.start_epoch)
            await self._maybe_live_buy(w, side, vwap, ask_t0, None, win_lbl, notify=False)
        except Exception as exc:
            LOG.warning("[LIVE RETRY] %s failed: %s", w.slug, type(exc).__name__)
        finally:
            w.live_pending = False

    def _shadow_peer_conflict(self, w: ActiveWindow, side: str) -> str | None:
        """Keep BTC/ETH 15m shadow fallback mutually exclusive with same-epoch live & shadow."""
        for other in getattr(self, "windows", {}).values():
            if other.slug == w.slug:
                continue
            if other.horizon_min != w.horizon_min or other.start_epoch != w.start_epoch:
                continue
            if other.symbol not in ("BTC", "ETH"):
                continue
            if (
                other.open_taker_side == side
                or (other.pending_taker and other.pending_taker_side == side)
                or other.shadow_side == side
                or (other.shadow_pending and other.shadow_pending_side == side)
            ):
                return other.symbol
        return None

    def _evaluate_shadow_fallback(
        self, w: ActiveWindow, data: Input, now_ts: float, secs_left: float
    ) -> None:
        """Run strictly paper-only hi-fav-15m fallback only when primary strategy has not traded."""
        pair = getattr(self, "shadow_strategies", {}).get((w.symbol, w.horizon_min))
        if pair is None:
            return
        if w.taker_entries_count > 0 or w.pending_taker or w.shadow_filled or w.shadow_pending:
            w.shadow_sig_side = None
            w.shadow_sig_streak = 0
            return
        sh_spec, sh_strat = pair
        sh_input = replace(
            data,
            open_taker_side=None,
            pending_taker=False,
            taker_entries=0,
            taker_stopped=False,
            last_close_ts=0.0,
        )
        try:
            out = sh_strat.decide(sh_input)
        except Exception:
            LOG.warning("shadow strategy %s failed", sh_spec.name, exc_info=True)
            return
        if out.halt or out.taker is None:
            w.shadow_sig_side = None
            w.shadow_sig_streak = 0
            return
        intent = out.taker
        w.shadow_sig_side, w.shadow_sig_streak, fire = self._confirm(
            w.shadow_sig_side, w.shadow_sig_streak, intent.side
        )
        if not fire:
            return
        w.shadow_sig_side = None
        w.shadow_sig_streak = 0
        # Paper shadow runs unrestricted 24/7; record peer conflict as telemetry instead of blocking.
        peer_conflict = self._shadow_peer_conflict(w, intent.side)
        sh_extra = merge_extra(out.extra, intent.extra)
        if peer_conflict is not None:
            sh_extra = merge_extra(sh_extra, {"peer_conflict": peer_conflict})
        if sh_spec.extra.get("starred"):
            sh_extra = merge_extra(sh_extra, {"starred": True})
        w.shadow_pending = True
        w.shadow_pending_side = intent.side
        tok = w.yes_token_id if intent.side == "UP" else w.no_token_id
        lad0 = self.books.get(tok)
        bid_t0 = lad0.best_bid if lad0 is not None else None
        asyncio.create_task(
            self._execute_delayed_shadow_entry(
                sh_spec,
                w,
                intent.side,
                tok,
                intent.p_model,
                intent.ask,
                secs_left,
                sh_extra,
            )
        )
        if not w.shadow_mf_pending and not w.shadow_mf_filled:
            w.shadow_mf_pending = True
            asyncio.create_task(
                self._execute_hifav_maker_fak_shadow(
                    sh_spec,
                    w,
                    intent.side,
                    tok,
                    intent.p_model,
                    intent.ask,
                    bid_t0,
                    secs_left,
                    sh_extra,
                )
            )
        if (
            sh_spec.extra.get("maker_only_shadow")
            and not w.shadow_mo_pending
            and not w.shadow_mo_filled
        ):
            w.shadow_mo_pending = True
            asyncio.create_task(
                self._execute_hifav_maker_fak_shadow(
                    sh_spec,
                    w,
                    intent.side,
                    tok,
                    intent.p_model,
                    intent.ask,
                    bid_t0,
                    secs_left,
                    sh_extra,
                    maker_only=True,
                )
            )

    async def _execute_delayed_shadow_entry(
        self,
        sh_spec: StrategySpec,
        w: ActiveWindow,
        side: str,
        token_id: str,
        p_bs_side: float,
        ask_t0: float,
        secs_left: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Pure-paper 1.2s real-depth fill for shadow fallback. Never touches live orders."""
        trig_ts = time.time()
        try:
            await asyncio.sleep(1.2)
            if w.taker_entries_count > 0 or w.pending_taker or w.shadow_filled:
                return
            lad = self.books.get(token_id)
            stake = sh_spec.stake_usd
            vwap, _, spent = walk_asks_usd(lad.asks if lad else [], stake)
            min_fill = min(5.0, stake * 0.5)
            lo_fill = max(0.05, sh_spec.min_entry_price - 0.03)
            hi_fill = min(0.95, sh_spec.max_entry_price + 0.03)
            if vwap is None or spent < min_fill or not (lo_fill <= vwap <= hi_fill):
                return
            slip_c = (vwap - ask_t0) * 100.0
            if slip_c > 1.50:
                return
            fee_u = float(polymarket_fee(vwap, w.taker_fee_rate))
            cost_px = vwap + fee_u
            if cost_px >= 0.999:
                return
            shares = spent / cost_px
            self.con.execute(
                """
                INSERT OR IGNORE INTO shadow_trades(
                    strategy_name, kind, slug, symbol, horizon_min, side,
                    trigger_ts, secs_to_end_entry, p_bs_entry, ask_t0,
                    fill_ts, fill_px_1200ms, fill_shares, fill_cost_usd,
                    slip_1200ms_c, run_tag, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    sh_spec.name,
                    sh_spec.kind,
                    w.slug,
                    w.symbol,
                    w.horizon_min,
                    side,
                    trig_ts,
                    secs_left,
                    p_bs_side,
                    ask_t0,
                    time.time(),
                    vwap,
                    shares,
                    spent,
                    slip_c,
                    self.run_tag,
                    encode_extra(extra),
                ),
            )
            self.con.commit()
            w.shadow_filled = True
            w.shadow_side = side
            LOG.info(
                "[%s SHADOW FILL 1.2s] %s %s %s | ask=%.1fc->fill=%.2fc (slip=%+.2fc) t=%.0fs",
                star_badge(sh_spec) or "SHADOW",
                sh_spec.name,
                w.slug,
                side,
                ask_t0 * 100.0,
                vwap * 100.0,
                slip_c,
                secs_left,
            )
        except Exception:
            LOG.warning("[SHADOW FILL] %s failed", w.slug, exc_info=True)
        finally:
            w.shadow_pending = False
            w.shadow_pending_side = None

    async def _execute_hifav_maker_fak_shadow(
        self,
        sh_spec: StrategySpec,
        w: ActiveWindow,
        side: str,
        token_id: str,
        p_bs_side: float,
        ask_t0: float,
        bid_t0: float | None,
        secs_left: float,
        extra: dict[str, Any] | None = None,
        *,
        post_latency_s: float = 0.5,
        wait_s: float = 3.0,
        poll_s: float = 0.1,
        maker_only: bool = False,
    ) -> None:
        """Pure-paper 3s Post-Only Maker@bid -> FAK (or Maker-Only) shadow channel."""
        trig_ts = time.time()
        strat_name = f"{sh_spec.name}-mo" if maker_only else f"{sh_spec.name}-mf"
        kind_name = "hi-fav-15m-mo" if maker_only else "hi-fav-15m-mf"
        stake = sh_spec.stake_usd
        min_fill = min(5.0, stake * 0.5)
        lo_fill = max(0.05, sh_spec.min_entry_price - 0.03)
        hi_fill = min(0.95, sh_spec.max_entry_price + 0.03)
        fak_cap = float(sh_spec.extra.get("fak_slip_cap_c", 1.50))
        filled_attr = "shadow_mo_filled" if maker_only else "shadow_mf_filled"
        pending_attr = "shadow_mo_pending" if maker_only else "shadow_mf_pending"
        try:
            if post_latency_s > 0.0:
                await asyncio.sleep(post_latency_s)
            if w.taker_entries_count > 0 or w.pending_taker or getattr(w, filled_attr):
                return

            fill_px: float | None = None
            shares = 0.0
            spent = 0.0
            slip_c = 0.0
            role = "TAKER"
            touch_seen = False
            limit_px = (
                round(float(bid_t0), 4)
                if bid_t0 is not None and lo_fill <= float(bid_t0) <= hi_fill
                else None
            )

            # Phase 1: 3s strict Post-Only Maker@bid (0% fee, strict ask < limit_px cross)
            if limit_px is not None:
                deadline = time.time() + max(0.0, wait_s)
                while True:
                    if w.taker_entries_count > 0 or w.pending_taker or getattr(w, filled_attr):
                        return
                    lad = self.books.get(token_id)
                    if lad is not None and lad.best_ask is not None:
                        if lad.best_ask <= limit_px + 1e-9:
                            touch_seen = True
                        if lad.best_ask < limit_px - 1e-9:
                            fill_px = limit_px
                            spent = stake
                            shares = spent / limit_px
                            slip_c = (limit_px - ask_t0) * 100.0
                            role = "MAKER"
                            break
                    if time.time() >= deadline or (w.end_epoch - time.time()) < 10.0:
                        break
                    await asyncio.sleep(min(poll_s, max(0.01, deadline - time.time())))

            # Phase 2: FAK fallback after 3s timeout (skipped when maker_only=True)
            if fill_px is None:
                if maker_only:
                    return
                if w.taker_entries_count > 0 or w.pending_taker or getattr(w, filled_attr):
                    return
                if (w.end_epoch - time.time()) < 10.0:
                    return
                lad = self.books.get(token_id)
                vwap, _, fak_spent = walk_asks_usd(lad.asks if lad else [], stake)
                if vwap is None or fak_spent < min_fill or not (lo_fill <= vwap <= hi_fill):
                    return
                fak_slip_c = (vwap - ask_t0) * 100.0
                if fak_slip_c > fak_cap:
                    return
                fee_u = float(polymarket_fee(vwap, w.taker_fee_rate))
                cost_px = vwap + fee_u
                if cost_px >= 0.999:
                    return
                fill_px = vwap
                spent = fak_spent
                shares = spent / cost_px
                slip_c = fak_slip_c
                role = "TAKER"

            fill_ts = time.time()
            meta_extra = merge_extra(
                extra,
                {
                    "starred": True,
                    "role": role,
                    "bid_t0": limit_px,
                    "touch_seen": touch_seen,
                    "wait_elapsed_s": round(fill_ts - trig_ts, 2),
                },
            )
            self.con.execute(
                """
                INSERT OR IGNORE INTO shadow_trades(
                    strategy_name, kind, slug, symbol, horizon_min, side,
                    trigger_ts, secs_to_end_entry, p_bs_entry, ask_t0,
                    fill_ts, fill_px_1200ms, fill_shares, fill_cost_usd,
                    slip_1200ms_c, run_tag, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    strat_name,
                    kind_name,
                    w.slug,
                    w.symbol,
                    w.horizon_min,
                    side,
                    trig_ts,
                    secs_left,
                    p_bs_side,
                    ask_t0,
                    fill_ts,
                    fill_px,
                    shares,
                    spent,
                    slip_c,
                    self.run_tag,
                    encode_extra(meta_extra),
                ),
            )
            self.con.commit()
            setattr(w, filled_attr, True)
            LOG.info(
                "[%s SHADOW HIFAV-%s %s] %s %s %s | ask=%.1fc->fill=%.2fc (slip=%+.2fc) wait=%.2fs t=%.0fs",
                star_badge(sh_spec) or "SHADOW",
                "MO" if maker_only else "MF",
                role,
                strat_name,
                w.slug,
                side,
                ask_t0 * 100.0,
                fill_px * 100.0,
                slip_c,
                fill_ts - trig_ts,
                secs_left,
            )
        except Exception:
            LOG.warning("[SHADOW HIFAV-%s] %s failed", "MO" if maker_only else "MF", w.slug, exc_info=True)
        finally:
            setattr(w, pending_attr, False)

    async def _execute_maker3s_shadow(
        self,
        spec: StrategySpec,
        w: ActiveWindow,
        side: str,
        token_id: str,
        p_mod: float,
        ask_t0: float,
        bid_t0: float | None,
        secs_left: float,
        extra: dict[str, Any] | None = None,
        *,
        post_latency_s: float = 0.5,
        wait_s: float = 3.0,
        poll_s: float = 0.1,
    ) -> None:
        """Pure-paper 3s Post-Only Maker-Only @bid channel (⭐ eth-15m-maker3s, 0% fee, no FAK chase)."""
        trig_ts = time.time()
        strat_name = f"{spec.name}-maker3s"
        stake = spec.stake_usd
        lo_px = max(0.05, spec.min_entry_price - 0.03)
        hi_px = min(0.95, spec.max_entry_price + 0.03)
        try:
            if bid_t0 is None or not (lo_px <= float(bid_t0) <= hi_px):
                return
            limit_px = round(float(bid_t0), 4)
            if post_latency_s > 0.0:
                await asyncio.sleep(post_latency_s)
            if w.maker3s_filled:
                return

            deadline = time.time() + max(0.0, wait_s)
            touch_seen = False
            filled = False
            while True:
                lad = self.books.get(token_id)
                if lad is not None and lad.best_ask is not None:
                    if lad.best_ask <= limit_px + 1e-9:
                        touch_seen = True
                    if lad.best_ask < limit_px - 1e-9:
                        filled = True
                        break
                if time.time() >= deadline or (w.end_epoch - time.time()) < 10.0:
                    break
                await asyncio.sleep(min(poll_s, max(0.01, deadline - time.time())))

            if not filled:
                LOG.info(
                    "[SHADOW MAKER3S MISS] %s %s %s | bid=%.1fc ask=%.1fc touch=%s t=%.0fs",
                    strat_name,
                    w.slug,
                    side,
                    limit_px * 100.0,
                    ask_t0 * 100.0,
                    touch_seen,
                    secs_left,
                )
                return

            fill_ts = time.time()
            shares = stake / limit_px
            slip_c = (limit_px - ask_t0) * 100.0
            meta_extra = merge_extra(
                extra,
                {
                    "starred": True,
                    "role": "MAKER",
                    "bid_t0": limit_px,
                    "touch_seen": touch_seen,
                    "wait_elapsed_s": round(fill_ts - trig_ts, 2),
                },
            )
            self.con.execute(
                """
                INSERT OR IGNORE INTO shadow_trades(
                    strategy_name, kind, slug, symbol, horizon_min, side,
                    trigger_ts, secs_to_end_entry, p_bs_entry, ask_t0,
                    fill_ts, fill_px_1200ms, fill_shares, fill_cost_usd,
                    slip_1200ms_c, run_tag, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    strat_name,
                    "v38-maker3s",
                    w.slug,
                    w.symbol,
                    w.horizon_min,
                    side,
                    trig_ts,
                    secs_left,
                    p_mod,
                    ask_t0,
                    fill_ts,
                    limit_px,
                    shares,
                    stake,
                    slip_c,
                    self.run_tag,
                    encode_extra(meta_extra),
                ),
            )
            self.con.commit()
            w.maker3s_filled = True
            LOG.info(
                "[⭐ SHADOW MAKER3S FILL] %s %s %s | bid=%.1fc (ask=%.1fc, imp=%+.2fc) wait=%.2fs t=%.0fs",
                strat_name,
                w.slug,
                side,
                limit_px * 100.0,
                ask_t0 * 100.0,
                slip_c,
                fill_ts - trig_ts,
                secs_left,
            )
        except Exception:
            LOG.warning("[SHADOW MAKER3S] %s failed", w.slug, exc_info=True)
        finally:
            w.maker3s_pending = False

    async def _execute_v38_maker_fak5s_shadow(
        self,
        spec: StrategySpec,
        w: ActiveWindow,
        side: str,
        token_id: str,
        p_mod: float,
        ask_t0: float,
        bid_t0: float | None,
        secs_left: float,
        extra: dict[str, Any] | None = None,
        *,
        post_latency_s: float = 0.5,
        wait_s: float = 5.0,
        poll_s: float = 0.1,
        fak_slip_cap_c: float = 1.50,
    ) -> None:
        """Pure-paper 5s Post-Only Maker@bid -> FAK shadow channel (🌟🌟 eth-15m-v38-mf5s, W1 Calmar 4.74)."""
        trig_ts = time.time()
        strat_name = f"{spec.name}-v38-mf5s"
        stake = spec.stake_usd
        min_fill = min(5.0, stake * 0.5)
        lo_px = max(0.05, spec.min_entry_price - 0.03)
        hi_px = min(0.95, spec.max_entry_price + 0.03)
        try:
            if post_latency_s > 0.0:
                await asyncio.sleep(post_latency_s)
            if w.maker_fak5s_filled:
                return

            fill_px: float | None = None
            shares = 0.0
            spent = 0.0
            slip_c = 0.0
            role = "TAKER"
            touch_seen = False
            limit_px = (
                round(float(bid_t0), 4)
                if bid_t0 is not None and lo_px <= float(bid_t0) <= hi_px
                else None
            )

            if limit_px is not None:
                deadline = time.time() + max(0.0, wait_s)
                while True:
                    if w.maker_fak5s_filled:
                        return
                    lad = self.books.get(token_id)
                    if lad is not None and lad.best_ask is not None:
                        if lad.best_ask <= limit_px + 1e-9:
                            touch_seen = True
                        if lad.best_ask < limit_px - 1e-9:
                            fill_px = limit_px
                            spent = stake
                            shares = spent / limit_px
                            slip_c = (limit_px - ask_t0) * 100.0
                            role = "MAKER"
                            break
                    if time.time() >= deadline or (w.end_epoch - time.time()) < 10.0:
                        break
                    await asyncio.sleep(min(poll_s, max(0.01, deadline - time.time())))

            if fill_px is None:
                if w.maker_fak5s_filled or (w.end_epoch - time.time()) < 10.0:
                    return
                lad = self.books.get(token_id)
                vwap, _, fak_spent = walk_asks_usd(lad.asks if lad else [], stake)
                if vwap is None or fak_spent < min_fill or not (lo_px <= vwap <= hi_px):
                    return
                fak_slip_c = (vwap - ask_t0) * 100.0
                if fak_slip_c > fak_slip_cap_c:
                    return
                fee_u = float(polymarket_fee(vwap, w.taker_fee_rate))
                cost_px = vwap + fee_u
                if cost_px >= 0.999:
                    return
                fill_px = vwap
                spent = fak_spent
                shares = spent / cost_px
                slip_c = fak_slip_c
                role = "TAKER"

            fill_ts = time.time()
            meta_extra = merge_extra(
                extra,
                {
                    "starred": True,
                    "role": role,
                    "bid_t0": limit_px,
                    "touch_seen": touch_seen,
                    "wait_elapsed_s": round(fill_ts - trig_ts, 2),
                },
            )
            self.con.execute(
                """
                INSERT OR IGNORE INTO shadow_trades(
                    strategy_name, kind, slug, symbol, horizon_min, side,
                    trigger_ts, secs_to_end_entry, p_bs_entry, ask_t0,
                    fill_ts, fill_px_1200ms, fill_shares, fill_cost_usd,
                    slip_1200ms_c, run_tag, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    strat_name,
                    "v38-mf5s",
                    w.slug,
                    w.symbol,
                    w.horizon_min,
                    side,
                    trig_ts,
                    secs_left,
                    p_mod,
                    ask_t0,
                    fill_ts,
                    fill_px,
                    shares,
                    spent,
                    slip_c,
                    self.run_tag,
                    encode_extra(meta_extra),
                ),
            )
            self.con.commit()
            w.maker_fak5s_filled = True
            LOG.info(
                "[%s SHADOW V38-MF5S %s] %s %s %s | ask=%.1fc->fill=%.2fc (slip=%+.2fc) wait=%.2fs t=%.0fs",
                star_badge(spec) or "SHADOW",
                role,
                strat_name,
                w.slug,
                side,
                ask_t0 * 100.0,
                fill_px * 100.0,
                slip_c,
                fill_ts - trig_ts,
                secs_left,
            )
        except Exception:
            LOG.warning("[SHADOW V38-MF5S] %s failed", w.slug, exc_info=True)
        finally:
            w.maker_fak5s_pending = False

    def _apply_output(
        self,
        spec: StrategySpec,
        w: ActiveWindow,
        out: Any,
        *,
        run_taker: bool,
        run_maker: bool,
        now_ts: float,
        secs_left: float,
        d_s5_sym: float,
        b_tbi: float,
    ) -> bool:
        """Turn a strategy output into confirmed orders. The strategy does not touch I/O."""
        fc = getattr(out, "forecast", None)
        min_fc_secs = 45.0 if spec.kind == "bs-htf-5m" else 60.0
        if fc is not None and min_fc_secs <= secs_left <= (w.horizon_min * 60 - 30.0):
            if out.taker is not None:
                f_rank = 48
            elif out.halt:
                f_rank = 45
            elif getattr(out, "skip_reason", ""):
                f_rank = 30 + max(int(out.skip_passed), 0)
            else:
                f_rank = 10
            self._note_forecast(
                w,
                fc,
                rank=f_rank,
                passed=max(int(getattr(out, "skip_passed", 0)), 0),
                secs_left=secs_left,
                ts=now_ts,
            )
        if out.halt:
            if getattr(out, "skip_reason", ""):
                self._note_no_order(w, out.skip_reason, 45)
            w.taker_sig_side = None
            w.taker_sig_streak = 0
            return True
        if (run_taker or w.open_taker_id is not None) and not w.pending_taker:
            if w.open_taker_id is not None:
                w.taker_sig_side = None
                w.taker_sig_streak = 0
                reason = out.exit_taker.reason if out.exit_taker is not None else None
                w.taker_exit_reason, w.taker_exit_streak, fire = self._confirm(
                    w.taker_exit_reason, w.taker_exit_streak, reason
                )
                if fire:
                    w.taker_exit_reason = None
                    w.taker_exit_streak = 0
                    w.pending_taker = True
                    tok = w.yes_token_id if w.open_taker_side == "UP" else w.no_token_id
                    asyncio.create_task(
                        self._execute_delayed_taker_exit(
                            w,
                            int(w.open_taker_id),
                            tok,
                            w.open_taker_shares,
                            w.open_taker_shares * w.open_taker_cost_px,
                            reason or "",
                        )
                    )
            elif run_taker and out.taker is not None:
                w.taker_exit_reason = None
                w.taker_exit_streak = 0
                intent = out.taker
                w.taker_sig_side, w.taker_sig_streak, fire = self._confirm(
                    w.taker_sig_side, w.taker_sig_streak, intent.side
                )
                if fire:
                    w.taker_sig_side = None
                    w.taker_sig_streak = 0
                    peer = self._same_epoch_peer_conflict(w, intent.side)
                    if peer is not None:
                        self._note_no_order(w, f"{intent.side} 同周期已有{peer}同向持仓", 46)
                    else:
                        w.pending_taker = True
                        w.pending_taker_side = intent.side
                        tok = w.yes_token_id if intent.side == "UP" else w.no_token_id
                        merged_extra = merge_extra(out.extra, intent.extra)
                        asyncio.create_task(
                            self._execute_delayed_taker_entry(
                                w,
                                intent.side,
                                tok,
                                intent.p_mm,
                                intent.p_model,
                                intent.ask,
                                intent.ev,
                                secs_left,
                                d_s5_sym,
                                b_tbi,
                                spec.stake_usd,
                                merged_extra,
                            )
                        )
                        if (
                            spec.extra.get("maker3s_shadow")
                            and not w.maker3s_pending
                            and not w.maker3s_filled
                        ):
                            w.maker3s_pending = True
                            lad0 = self.books.get(tok)
                            bid_t0 = lad0.best_bid if lad0 is not None else None
                            asyncio.create_task(
                                self._execute_maker3s_shadow(
                                    spec,
                                    w,
                                    intent.side,
                                    tok,
                                    intent.p_model,
                                    intent.ask,
                                    bid_t0,
                                    secs_left,
                                    merged_extra,
                                )
                            )
                        if (
                            spec.extra.get("maker_fak5s_shadow")
                            and not w.maker_fak5s_pending
                            and not w.maker_fak5s_filled
                        ):
                            w.maker_fak5s_pending = True
                            lad0 = self.books.get(tok)
                            bid_t0 = lad0.best_bid if lad0 is not None else None
                            asyncio.create_task(
                                self._execute_v38_maker_fak5s_shadow(
                                    spec,
                                    w,
                                    intent.side,
                                    tok,
                                    intent.p_model,
                                    intent.ask,
                                    bid_t0,
                                    secs_left,
                                    merged_extra,
                                )
                            )
                else:
                    self._note_no_order(w, f"{intent.side} 信号未连续两拍", 40)
            else:
                w.taker_sig_side = None
                w.taker_sig_streak = 0
                w.taker_exit_reason = None
                w.taker_exit_streak = 0
                if getattr(out, "skip_reason", ""):
                    self._note_no_order(w, out.skip_reason, 30 + max(int(out.skip_passed), 0))
        if w.open_maker_id is not None and not w.pending_maker_exit:
            reason_m = out.exit_maker.reason if out.exit_maker is not None else None
            w.maker_exit_reason, w.maker_exit_streak, fire_m = self._confirm(
                w.maker_exit_reason, w.maker_exit_streak, reason_m
            )
            if fire_m:
                w.maker_exit_reason = None
                w.maker_exit_streak = 0
                w.pending_maker_exit = True
                m_tok = w.yes_token_id if w.open_maker_side == "UP" else w.no_token_id
                asyncio.create_task(
                    self._execute_delayed_maker_exit(
                        w,
                        int(w.open_maker_id),
                        m_tok,
                        w.open_maker_shares,
                        w.open_maker_shares * w.open_maker_cost_px,
                        reason_m or "",
                    )
                )
        if (
            run_maker
            and out.maker is not None
            and w.pending_maker_id is None
            and w.open_maker_id is None
        ):
            posted = out.maker
            w.maker_sig_side, w.maker_sig_streak, fire_post = self._confirm(
                w.maker_sig_side, w.maker_sig_streak, posted.side
            )
            if fire_post:
                w.maker_sig_side = None
                w.maker_sig_streak = 0
                extra = merge_extra(out.extra, posted.extra)
                cur = self.con.execute(
                    """
                    INSERT INTO maker_orders(
                        slug, symbol, horizon_min, side, post_ts, secs_to_end_post,
                        limit_px, p_model_post, ev_post, notional_usd, run_tag,
                        strategy_name, extra_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        w.slug,
                        w.symbol,
                        w.horizon_min,
                        posted.side,
                        now_ts,
                        secs_left,
                        posted.limit_px,
                        posted.p_model,
                        posted.ev,
                        spec.stake_usd,
                        self.run_tag,
                        spec.name,
                        encode_extra(extra),
                    ),
                )
                self.con.commit()
                mid = int(cur.lastrowid)
                w.pending_maker_id = mid
                tok_m = w.yes_token_id if posted.side == "UP" else w.no_token_id
                self.maker_live[mid] = {
                    "window": w,
                    "side": posted.side,
                    "token_id": tok_m,
                    "limit_px": posted.limit_px,
                    "p_mod": posted.p_model,
                    "ev_post": posted.ev,
                    "post_ts": now_ts,
                    "stake_usd": spec.stake_usd,
                    "max_fills": spec.max_maker_fills,
                    "strategy_name": spec.name,
                    "extra": extra,
                }
        else:
            w.maker_sig_side = None
            w.maker_sig_streak = 0
        return False

    async def _flush_series_chunked(
        self, *, chunk_size: int = 250, max_chunks: int | None = None
    ) -> int:
        total = 0
        chunks = 0
        while len(self.series) > 0:
            wrote = self.series.flush_quiet(self.con, max_rows=chunk_size)
            if wrote <= 0:
                break
            total += wrote
            chunks += 1
            if max_chunks is not None and chunks >= max_chunks:
                break
            if len(self.series) > 0:
                await asyncio.sleep(0)
        return total

    async def _decision_loop(self) -> None:
        while not self.stop_event.is_set():
            self._refresh_strategies()
            t_start = time.perf_counter()
            now_ts = time.time()
            if (now_ts - getattr(self, "_last_model_check_ts", 0.0)) >= 60.0:
                await asyncio.to_thread(self._refresh_models, now_ts)
            now_sec = int(now_ts)
            if (now_ts - self.start_ts) < 65.0:
                for spec in self.catalog.specs:
                    closed = self.windows.get(spec.market)
                    if closed is not None:
                        self._maybe_push_no_order(spec, closed)
                        self._schedule_live_retry(spec, closed, now_ts)
                await self._flush_series_chunked(chunk_size=250, max_chunks=2)
                self._last_series_flush_ts = now_ts
                await asyncio.sleep(1.0)
                continue
            frames = self.feed.build_live_frames(now_sec)
            if frames is not None:
                feats = await asyncio.to_thread(self._compute_all_features, frames)
                sym_slopes = {
                    s: self.feed.get_asset_d_slope_5s(s, now_sec)
                    for s in frames
                }
                d_s5 = sym_slopes.get("ETH", 0.0)
                b_tbi = self.feed.compute_btc_tbi_15s(now_sec)

                preds: dict[tuple[str, int], tuple[float, float, float, float]] = {}
                pending_ticks: list[tuple[Any, ...]] = []
                for spec in self._decision_specs():
                    sym, h_min = spec.symbol, spec.horizon_min
                    if sym not in feats:
                        continue
                    run_taker = spec.enabled and spec.taker
                    run_maker = spec.enabled and spec.maker
                    w = self.windows.get((sym, h_min))
                    if w is None or w.spot_open is None:
                        if w is not None and w.spot_open is None:
                            self._note_no_order(w, "没有开盘价", 10)
                        continue
                    open_pos = (
                        w.open_taker_id is not None
                        or w.pending_taker
                        or w.open_maker_id is not None
                        or w.pending_maker_id is not None
                        or w.pending_maker_exit
                    )
                    if not spec.enabled and not open_pos:
                        continue
                    has_bundle = self._ensure_bundle(sym, h_min)
                    if not has_bundle and spec.kind != "bs-htf-5m":
                        self._note_no_order(w, "模型没有加载", 10)
                        continue
                    secs_left = w.end_epoch - now_ts
                    if secs_left < 20.0 or secs_left > (h_min * 60 - 15.0):
                        continue
                    y_lad = self.books.get(w.yes_token_id)
                    n_lad = self.books.get(w.no_token_id)
                    if not y_lad or not n_lad or y_lad.best_bid is None or y_lad.best_ask is None:
                        if 20.0 <= secs_left <= (h_min * 60 - 30.0):
                            self._note_no_order(w, "没有盘口", 12)
                        continue

                    v_arr, a_arr = feats[sym]
                    v_row = v_arr[-1]
                    a_row = a_arr[-1]
                    v15_bps = float(v_row[2]) * 1e4
                    spot_now = self.feed.get_live_oracle_spot(sym, now_ts)
                    spot_eval, secs_eval = self.feed.get_twap_eval_state(
                        sym, w.end_epoch, now_ts, spot_now
                    )
                    if has_bundle:
                        p_bs, p_mm, p_mod_raw = self.bundles[(sym, h_min)].predict_point(
                            v_row,
                            a_row,
                            spot_now=spot_eval,
                            spot_open=w.spot_open,
                            secs_to_end=secs_eval,
                        )
                        p_entry = _calibrate_live_prob(p_mod_raw, h_min)
                    else:
                        sig_1s = self._rolling_sigma_1s(frames, sym)
                        p_bs = realtime_bs_prob(
                            spot_now=spot_eval,
                            spot_open=w.spot_open,
                            secs_left=secs_eval,
                            sigma_1s=sig_1s,
                        )
                        p_mm = p_bs
                        p_mod_raw = p_bs
                        p_entry = p_bs
                    preds[(sym, h_min)] = (p_bs, p_mm, p_mod_raw, p_entry)

                    mid_y = 0.5 * (y_lad.best_bid + y_lad.best_ask)
                    taker_mm, taker_p = p_mm, p_entry
                    if has_bundle and run_taker and spec.entry_model != "rolling":
                        # 末行是滚动线。两币上一根自然分钟线必须同时闭合。
                        minute = now_sec // 60 * 60 - 60
                        sym_df = frames[sym]
                        ref_df = frames["ETH"] if sym == "BTC" else frames["BTC"]
                        aligned = sym_df.index.equals(ref_df.index)
                        if aligned and sym_df.index[-2].timestamp() == minute:
                            taker_mm, taker_p = closed_taker_probability(
                                self.bundles[(sym, h_min)], v_arr[-2], a_arr[-2],
                                spot_eval, w.spot_open, secs_eval,
                                mid_y if spec.entry_model == "closed-mid" else None,
                            )
                        else:
                            taker_p = math.nan
                    if spec.kind == "bs-htf-5m":
                        taker_p_eff = p_bs
                        self.latest_taker[(sym, h_min)] = (w.slug, p_bs, p_bs)
                    else:
                        _pt_raw = spec.extra.get("prob_temp")
                        _pt_override = (
                            float(_pt_raw)
                            if isinstance(_pt_raw, (int, float))
                            and math.isfinite(float(_pt_raw))
                            and float(_pt_raw) > 0.0
                            else None
                        )
                        use_amp = (
                            spec.kind == "v38"
                            and (spec.alpha_gain != 1.0 or _pt_override is not None)
                            and math.isfinite(taker_p)
                        )
                        taker_p_eff = (
                            amplify_alpha_prob(
                                taker_mm, p_mod_raw, h_min, spec.alpha_gain, temp=_pt_override
                            )
                            if use_amp
                            else taker_p
                        )
                        self.latest_taker[(sym, h_min)] = (w.slug, taker_mm, taker_p_eff)
                    spr_c = (y_lad.best_ask - y_lad.best_bid) * 100.0
                    denom = p_entry - p_mm
                    lam_mm = ((mid_y - p_mm) / denom) if abs(denom) > 0.008 else None

                    in_entry_window = secs_left <= (h_min * 60 - 30.0)
                    d_s5_sym = sym_slopes[sym]
                    ret3_sym = self.feed.get_recent_return_bps(sym, now_sec, 3)
                    taker_tok = (
                        w.yes_token_id if w.open_taker_side == "UP" else w.no_token_id
                    )
                    maker_tok = (
                        w.yes_token_id if w.open_maker_side == "UP" else w.no_token_id
                    )
                    held_taker = (
                        now_ts - w.open_taker_fill_ts if w.open_taker_fill_ts > 0.0 else 0.0
                    )
                    held_maker = (
                        now_ts - w.open_maker_fill_ts if w.open_maker_fill_ts > 0.0 else 0.0
                    )
                    if math.isfinite(taker_p_eff):
                        w.p_history.append((now_ts, taker_p_eff))
                        cutoff_p = now_ts - 35.0
                        while w.p_history and w.p_history[0][0] < cutoff_p:
                            w.p_history.pop(0)
                    if len(w.p_history) >= 3 and math.isfinite(taker_p_eff):
                        p_vals = [pv for _, pv in w.p_history]
                        dd_30s_up: float | None = taker_p_eff - max(p_vals)
                        dd_30s_down: float | None = min(p_vals) - taker_p_eff
                    else:
                        dd_30s_up = None
                        dd_30s_down = None
                    if spec.kind == "v37":
                        dp_up, ob_up = _compute_causal_momentum(self.con, w.slug, now_ts, "UP")
                        dp_dn, ob_dn = _compute_causal_momentum(self.con, w.slug, now_ts, "DOWN")
                    else:
                        dp_up, ob_up, dp_dn, ob_dn = None, None, None, None
                    peer_sym = "ETH" if sym == "BTC" else "BTC"
                    peer_w = self.windows.get((peer_sym, h_min))
                    peer_mid_y: float | None = None
                    if (
                        peer_w is not None
                        and peer_w.slug != w.slug
                        and peer_w.start_epoch == w.start_epoch
                    ):
                        p_lad = self.books.get(peer_w.yes_token_id)
                        if (
                            p_lad is not None
                            and p_lad.best_bid is not None
                            and p_lad.best_ask is not None
                        ):
                            peer_mid_y = 0.5 * (p_lad.best_bid + p_lad.best_ask)
                    cross_rel_up = (mid_y - peer_mid_y) if peer_mid_y is not None else None
                    htf_mid_y: float | None = None
                    if h_min == 5:
                        htf_w = self.windows.get((sym, 15))
                        if htf_w is not None:
                            h_lad = self.books.get(htf_w.yes_token_id)
                            if (
                                h_lad is not None
                                and h_lad.best_bid is not None
                                and h_lad.best_ask is not None
                            ):
                                htf_mid_y = 0.5 * (h_lad.best_bid + h_lad.best_ask)
                    cb_px, cb_prem_bps, cb_lead_5s_bps = self.feed.get_coinbase_telemetry(
                        sym, now_sec
                    )
                    cur_1m_ret_bps = self.feed.get_current_1m_return_bps(sym, now_sec)
                    data = Input(
                        ts=now_ts,
                        symbol=sym,
                        horizon_min=h_min,
                        slug=w.slug,
                        secs_left=secs_left,
                        in_entry_window=in_entry_window,
                        p_entry=p_entry,
                        p_model_raw=p_mod_raw,
                        taker_mm=taker_mm,
                        taker_p=taker_p,
                        yes_bid=y_lad.best_bid,
                        yes_ask=y_lad.best_ask,
                        no_bid=n_lad.best_bid,
                        no_ask=n_lad.best_ask,
                        ret3_bps=ret3_sym,
                        slope_5s=d_s5_sym,
                        fee_rate=w.taker_fee_rate,
                        hour_utc=datetime.now(UTC).hour,
                        taker_entries=w.taker_entries_count,
                        taker_stopped=w.taker_stopped_out,
                        last_close_ts=w.last_trade_close_ts,
                        pending_taker=w.pending_taker,
                        open_taker_side=w.open_taker_side,
                        open_taker_cost=w.open_taker_cost_px,
                        open_taker_held_s=held_taker,
                        taker_net_bid=(
                            self._net_bid(taker_tok, w.open_taker_shares, w.taker_fee_rate)
                            if w.open_taker_id is not None
                            else None
                        ),
                        pending_maker=w.pending_maker_id is not None,
                        open_maker_side=w.open_maker_side,
                        open_maker_cost=w.open_maker_cost_px,
                        open_maker_held_s=held_maker,
                        maker_net_bid=(
                            self._net_bid(maker_tok, w.open_maker_shares, w.taker_fee_rate)
                            if w.open_maker_id is not None
                            else None
                        ),
                        maker_fills=w.maker_fills_count,
                        maker_last_side=w.maker_last_fill_side,
                        maker_last_px=w.maker_last_fill_px,
                        last_maker_ts=w.last_maker_ts,
                        maker_cooldown=w.last_maker_cooldown,
                        dp_up=dp_up,
                        ob_up=ob_up,
                        dp_down=dp_dn,
                        ob_down=ob_dn,
                        extra={
                            "eth_d_slope_5s": d_s5,
                            "btc_tbi_15s": b_tbi,
                            "spread_c": spr_c,
                            "lambda_mm": lam_mm,
                            "open_source": w.open_source,
                            "dd_30s_up": dd_30s_up,
                            "dd_30s_down": dd_30s_down,
                            "alpha_tilt_up": p_mod_raw - taker_mm,
                            "peer_mid": peer_mid_y,
                            "cross_rel_up": cross_rel_up,
                            "p_bs": p_bs,
                            "htf_mid": htf_mid_y,
                            "cb_px": cb_px,
                            "cb_premium_bps": cb_prem_bps,
                            "cb_lead_5s_bps": cb_lead_5s_bps,
                            "v15_bps": v15_bps,
                            "cur_1m_ret_bps": cur_1m_ret_bps,
                        },
                    )
                    try:
                        out = self._strategy_for(spec).decide(data)
                    except Exception:
                        LOG.warning("strategy %s failed", spec.name, exc_info=True)
                        out = Output()
                    if now_ts - w.last_log_ts >= 10.0:
                        w.last_log_ts = now_ts
                        pending_ticks.append(
                            (
                                now_ts,
                                w.slug,
                                sym,
                                h_min,
                                secs_left,
                                spot_now,
                                p_bs,
                                p_mm,
                                p_mod_raw,
                                y_lad.best_bid,
                                y_lad.best_ask,
                                n_lad.best_bid,
                                n_lad.best_ask,
                                mid_y,
                                spr_c,
                                lam_mm,
                                d_s5,
                                b_tbi,
                                encode_extra(out.extra),
                            )
                        )
                    try:
                        self.series.record_decision(
                            ts=now_ts,
                            slug=w.slug,
                            symbol=sym,
                            horizon_min=h_min,
                            secs_to_end=secs_left,
                            spot_now=spot_now,
                            spot_open=w.spot_open,
                            open_source=w.open_source,
                            spot_eval=spot_eval,
                            secs_eval=secs_eval,
                            p_bs=p_bs,
                            p_mm=p_mm,
                            p_model=p_mod_raw,
                            p_entry=p_entry,
                            taker_mm=taker_mm,
                            taker_p=taker_p,
                            yes_bid=y_lad.best_bid,
                            yes_ask=y_lad.best_ask,
                            no_bid=n_lad.best_bid,
                            no_ask=n_lad.best_ask,
                            yes_bids=book_levels(y_lad.bids),
                            yes_asks=book_levels(y_lad.asks),
                            no_bids=book_levels(n_lad.bids),
                            no_asks=book_levels(n_lad.asks),
                            ret3_bps=ret3_sym,
                            d_slope_5s=d_s5_sym,
                            eth_d_slope_5s=d_s5,
                            btc_tbi_15s=b_tbi,
                            fee_rate=w.taker_fee_rate,
                            extra=merge_extra(
                                out.extra,
                                {
                                    k: round(v, 4)
                                    for k, v in (
                                        ("peer_mid", peer_mid_y),
                                        ("cross_rel_up", cross_rel_up),
                                        ("htf_mid", htf_mid_y),
                                        ("cb_prem_bps", cb_prem_bps),
                                        ("cb_lead_5s_bps", cb_lead_5s_bps),
                                        ("v15_bps", v15_bps),
                                    )
                                    if v is not None
                                },
                            ),
                        )
                    except Exception:
                        LOG.warning("decision tape record failed", exc_info=True)
                    if self._apply_output(
                        spec,
                        w,
                        out,
                        run_taker=run_taker,
                        run_maker=run_maker,
                        now_ts=now_ts,
                        secs_left=secs_left,
                        d_s5_sym=d_s5_sym,
                        b_tbi=b_tbi,
                    ):
                        continue
                    self._evaluate_shadow_fallback(w, data, now_ts, secs_left)

                if pending_ticks:
                    self.con.executemany(
                        """
                        INSERT INTO market_ticks(
                            ts, slug, symbol, horizon_min, secs_to_end, spot_now,
                            p_bs_rt, p_mm_rt, p_model, yes_bid, yes_ask, no_bid, no_ask,
                            mid_yes, spread_c, lambda_mm, eth_d_slope_5s, btc_tbi_15s,
                            extra_json
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        pending_ticks,
                    )
                    self.con.commit()
                await asyncio.sleep(0)
                await self._run_portfolio_strategies(
                    frames,
                    preds,
                    sym_slopes,
                    now_ts,
                    now_sec,
                    feats=feats,
                    btc_tbi_15s=b_tbi,
                )
                self._update_open_makers(preds, sym_slopes, now_sec)

            digest_interval = self.catalog.notifications.digest_minutes * 60
            if now_ts - self.last_digest_ts >= digest_interval:
                self.last_digest_ts = now_ts
                await asyncio.sleep(0)
                self._log_digest()
                await asyncio.sleep(0)
            for spec in self.catalog.primary_specs():
                closed = self.windows.get(spec.market)
                if closed is not None:
                    self._maybe_push_no_order(spec, closed)
                    self._schedule_live_retry(spec, closed, now_ts)

            if (
                len(self.series) >= 120
                or (now_ts - getattr(self, "_last_series_flush_ts", 0.0)) >= 2.0
            ):
                await self._flush_series_chunked(chunk_size=250, max_chunks=2)
                self._last_series_flush_ts = now_ts
            elapsed = time.perf_counter() - t_start
            await asyncio.sleep(max(0.15, 1.0 - elapsed))

    def _rolling_sigma_1s(self, frames: dict[str, pd.DataFrame], sym: str) -> float:
        df = frames.get(sym)
        if df is not None and len(df) >= 10:
            closes = df["close"].tail(31).to_numpy(dtype=float)
            valid = closes[closes > 0]
            if len(valid) >= 10:
                rets = np.diff(np.log(valid))
                std_1m = float(np.std(rets, ddof=1))
                if math.isfinite(std_1m) and std_1m > 1e-6:
                    return max(1e-5, std_1m / math.sqrt(60.0))
        return 0.00008

    async def _run_portfolio_strategies(
        self,
        frames: dict[str, pd.DataFrame],
        preds: dict[tuple[str, int], tuple[float, float, float, float]],
        sym_slopes: dict[str, float],
        now_ts: float,
        now_sec: int,
        feats: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        btc_tbi_15s: float | None = None,
    ) -> None:
        """在框架层共享基础设施上并行推进所有已启用的多笔/做市/Merge 策略（纸盘 + 实盘）。"""
        portfolio_specs = [s for s in self.catalog.portfolio_specs() if s.enabled]
        if not portfolio_specs or getattr(self, "portfolio_paper", None) is None:
            return
        recorded_tape: set[tuple[str, int]] = set(preds.keys())
        live_btc_tbi_15s = (
            btc_tbi_15s
            if btc_tbi_15s is not None
            else self.feed.compute_btc_tbi_15s(now_sec)
        )
        for spec in portfolio_specs:
            sym, h_min = spec.symbol, spec.horizon_min
            w = self.windows.get((sym, h_min))
            if w is None or w.spot_open is None:
                continue
            secs_left = w.end_epoch - now_ts
            if secs_left < 2.0 or secs_left > (h_min * 60):
                continue
            y_lad = self.books.get(w.yes_token_id)
            n_lad = self.books.get(w.no_token_id)
            if (
                not y_lad
                or not n_lad
                or (y_lad.best_bid is None and y_lad.best_ask is None)
                or (n_lad.best_bid is None and n_lad.best_ask is None)
            ):
                continue
            spot_now = self.feed.get_live_oracle_spot(sym, now_ts)
            if spot_now is None or spot_now <= 0:
                continue
            spot_eval, secs_eval = self.feed.get_twap_eval_state(
                sym, w.end_epoch, now_ts, spot_now
            )
            bundle = self.bundles.get((sym, h_min))
            model_age_h = 0.0
            if bundle is not None:
                val_end_str = bundle.meta.get("val_end")
                if val_end_str:
                    try:
                        val_end_dt = datetime.fromisoformat(str(val_end_str))
                        model_age_h = max(0.0, (now_ts - val_end_dt.timestamp()) / 3600.0)
                    except Exception:
                        model_age_h = 0.0
            if (sym, h_min) in preds:
                p_bs, _p_mm, _p_raw, p_entry = preds[(sym, h_min)]
            else:
                predicted = False
                if bundle is not None and feats is not None and sym in feats:
                    try:
                        v_arr, a_arr = feats[sym]
                        p_bs, _p_mm, p_mod_raw = bundle.predict_point(
                            v_arr[-1],
                            a_arr[-1],
                            spot_now=spot_eval,
                            spot_open=w.spot_open,
                            secs_to_end=secs_eval,
                        )
                        p_entry = _calibrate_live_prob(p_mod_raw, h_min)
                        predicted = True
                    except Exception:
                        predicted = False
                if not predicted:
                    sig_1s = self._rolling_sigma_1s(frames, sym)
                    p_bs = realtime_bs_prob(
                        spot_now=spot_eval,
                        spot_open=w.spot_open,
                        secs_left=secs_eval,
                        sigma_1s=sig_1s,
                    )
                    p_entry = p_bs
            ret3_sym = self.feed.get_recent_return_bps(sym, now_sec, 3)
            ret5_sym = self.feed.get_recent_return_bps(sym, now_sec, 5)
            ret60_sym = self.feed.get_recent_return_bps(sym, now_sec, 60)
            sigma_1s_bps = self.feed.get_recent_sigma_1s_bps(sym, now_sec, 120)
            cur_1m_ret_bps = self.feed.get_current_1m_return_bps(sym, now_sec)
            slope_sym = sym_slopes.get(sym, 0.0)
            y_asks = tuple((float(p), float(s)) for p, s in y_lad.asks[:12])
            n_asks = tuple((float(p), float(s)) for p, s in n_lad.asks[:12])
            tick = PortfolioTick(
                ts=now_ts,
                slug=w.slug,
                symbol=sym,
                horizon_min=h_min,
                secs_left=secs_left,
                spot_now=spot_eval,
                spot_open=w.spot_open,
                p_bs_up=p_bs,
                p_model_up=p_entry,
                yes_bid=y_lad.best_bid,
                yes_ask=y_lad.best_ask,
                no_bid=n_lad.best_bid,
                no_ask=n_lad.best_ask,
                ret3_bps=ret3_sym,
                slope_5s=slope_sym,
                fee_rate=w.taker_fee_rate,
                yes_asks=y_asks,
                no_asks=n_asks,
                ret5_bps=ret5_sym,
                ret60_bps=ret60_sym,
                btc_tbi_15s=live_btc_tbi_15s,
                model_age_hours=model_age_h,
                spot_sigma_1s_bps=sigma_1s_bps,
                cur_1m_ret_bps=cur_1m_ret_bps,
            )
            win_lbl = _fmt_win_bjt(sym, h_min, w.start_epoch)
            is_live_port = getattr(self, "portfolio_live", None) is not None and spec.live
            paper_deferred: list[str] = []
            try:
                paper_deferred = self.portfolio_paper.on_market_tick(
                    spec=spec,
                    tick=tick,
                    win_lbl=win_lbl,
                    notify=not is_live_port,
                )
            except Exception:
                LOG.warning("portfolio paper strategy %s tick failed", spec.name, exc_info=True)
            if is_live_port and self.portfolio_live is not None:
                try:
                    await self.portfolio_live.on_market_tick(
                        spec=spec,
                        tick=tick,
                        yes_token_id=w.yes_token_id,
                        no_token_id=w.no_token_id,
                        condition_id=w.condition_id,
                        end_epoch=w.end_epoch,
                        min_shares=w.min_shares,
                        tick_size=w.tick_size,
                        win_lbl=win_lbl,
                    )
                except Exception:
                    LOG.warning("portfolio live strategy %s tick failed", spec.name, exc_info=True)
                if paper_deferred and not self.portfolio_live.has_window_order_or_fill(
                    spec.name, w.slug
                ):
                    skip_reason = (
                        self.portfolio_live.last_skip_reason(spec.name, w.slug)
                        or "实盘未下单/未成交"
                    )
                    for msg in paper_deferred:
                        self.push.send(
                            f"{msg}\n↪️ 实盘未下单({skip_reason})，已回退推送纸盘"
                        )
            # 对无主策略的市场（如 BTC 5m）补录 decision_tape，沉淀因果盘口录像供后续回放
            if (sym, h_min) not in recorded_tape:
                recorded_tape.add((sym, h_min))
                try:
                    self.series.record_decision(
                        ts=now_ts,
                        slug=w.slug,
                        symbol=sym,
                        horizon_min=h_min,
                        secs_to_end=secs_left,
                        spot_now=spot_now,
                        spot_open=w.spot_open,
                        open_source=w.open_source,
                        spot_eval=spot_eval,
                        secs_eval=secs_eval,
                        p_bs=p_bs,
                        p_mm=p_bs,
                        p_model=p_entry,
                        p_entry=p_entry,
                        taker_mm=p_bs,
                        taker_p=p_entry,
                        yes_bid=y_lad.best_bid,
                        yes_ask=y_lad.best_ask,
                        no_bid=n_lad.best_bid,
                        no_ask=n_lad.best_ask,
                        yes_bids=book_levels(y_lad.bids),
                        yes_asks=book_levels(y_lad.asks),
                        no_bids=book_levels(n_lad.bids),
                        no_asks=book_levels(n_lad.asks),
                        ret3_bps=ret3_sym,
                        d_slope_5s=slope_sym,
                        eth_d_slope_5s=sym_slopes.get("ETH", 0.0),
                        btc_tbi_15s=live_btc_tbi_15s,
                        fee_rate=w.taker_fee_rate,
                        extra={"source": "portfolio_shared_feed"},
                    )
                except Exception:
                    LOG.debug("portfolio tape record failed %s", w.slug)
            await asyncio.sleep(0)

    def _log_digest(self) -> None:
        (tw, tl, t_dyn, t_hold), (mw, ml, m_pnl, _) = self._v3_tg_stats()
        tk_cnt = self.con.execute(
            "SELECT COUNT(*), AVG(slip_1200ms_c) FROM taker_trades WHERE run_tag=?",
            (self.run_tag,),
        ).fetchone()
        mk_cnt = self.con.execute(
            "SELECT COUNT(*), SUM(CASE WHEN status='FILLED' THEN 1 ELSE 0 END) "
            "FROM maker_orders WHERE run_tag=?",
            (self.run_tag,),
        ).fetchone()
        lam = self.con.execute(
            """
            SELECT AVG(lambda_mm) FROM market_ticks
            WHERE id > (SELECT COALESCE(MAX(id), 0) - 2000 FROM market_ticks)
              AND lambda_mm BETWEEN -1.0 AND 2.0
            """
        ).fetchone()[0]
        b_btc = self.feed.basis_ema.get("BTC")
        b_eth = self.feed.basis_ema.get("ETH")
        basis_str = (
            f"BTC={b_btc:+.1f}/ETH={b_eth:+.2f}"
            if b_btc is not None and b_eth is not None
            else "n/a"
        )
        fc_rows = self.con.execute(
            """
            SELECT horizon_min, COUNT(*), SUM(pred_correct),
                   SUM(CASE WHEN traded=0 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN traded=0 AND pred_correct=1 THEN 1 ELSE 0 END)
            FROM window_forecasts
            WHERE run_tag=? AND settled=1
            GROUP BY horizon_min
            ORDER BY horizon_min DESC
            """,
            (self.run_tag,),
        ).fetchall()
        fc_parts = []
        for h_m, f_n, f_ok, nt_n, nt_ok in fc_rows:
            acc = (100.0 * (f_ok or 0) / f_n) if f_n else 0.0
            fc_parts.append(f"{h_m}m={int(f_ok or 0)}/{int(f_n)}({acc:.0f}%,pass={int(nt_ok or 0)}/{int(nt_n or 0)})")
        fc_str = " ".join(fc_parts) if fc_parts else "n/a"
        sh_rows = self.con.execute(
            """
            SELECT strategy_name,
                   COUNT(*),
                   SUM(CASE WHEN settled=1 AND hold_pnl_usd>0 THEN 1 ELSE 0 END),
                   SUM(CASE WHEN settled=1 AND hold_pnl_usd<=0 THEN 1 ELSE 0 END),
                   COALESCE(SUM(CASE WHEN settled=1 THEN hold_pnl_usd ELSE 0 END), 0.0)
            FROM shadow_trades
            WHERE run_tag=?
            GROUP BY strategy_name
            ORDER BY strategy_name
            """,
            (self.run_tag,),
        ).fetchall()
        sh_parts = [
            f"{self._strategy_label_by_name(str(rn))}:{int(rc or 0)}({int(rw or 0)}/{int(rl or 0)},${float(rp or 0.0):+.2f})"
            for rn, rc, rw, rl, rp in sh_rows
        ]
        sh_str = " ".join(sh_parts) if sh_parts else "n=0"
        LOG.info(
            "[HEARTBEAT %s] ws=(sp=%d pp=%d clob=%d rtds=%d cb=%d) basis=(%s) lam_mm=%s | "
            "TAKER n=%d w/l=%d/%d dyn=$%+.2f hold=$%+.2f avg_slip=%+.2fc | "
            "MAKER post=%d fill=%d w/l=%d/%d pnl=$%+.2f | SHADOW %s | FCST %s",
            self.run_tag,
            self.feed.spot_msg_count,
            self.feed.perp_msg_count,
            self.feed.clob_msg_count,
            self.feed.rtds_msg_count,
            self.feed.cb_msg_count,
            basis_str,
            f"{lam:.2f}" if lam is not None else "n/a",
            int(tk_cnt[0] or 0),
            tw,
            tl,
            t_dyn,
            t_hold,
            float(tk_cnt[1] or 0.0),
            int(mk_cnt[0] or 0),
            int(mk_cnt[1] or 0),
            mw,
            ml,
            m_pnl,
            sh_str,
            fc_str,
        )
        since = time.time() - 1800.0
        (pw, pl, p_dyn, _), _ = self._v3_tg_stats(since)
        opened = int(
            self.con.execute(
                "SELECT COUNT(*) FROM taker_trades WHERE run_tag=? AND fill_ts>=?",
                (self.run_tag, since),
            ).fetchone()[0]
            or 0
        )
        paper_trades, _ = load_trades(self.db_path, "paper")
        stats_lines = format_stats_brief(filter_trades(paper_trades, days=30), "🧪 纸盘")
        if self.live is not None:
            live_db = self.db_path.parent.parent / "live" / "reactive" / "live.sqlite3"
            live_trades, _ = load_trades(live_db, "live")
            stats_lines.extend(format_stats_brief(filter_trades(live_trades, days=30), "💰 实盘"))
        self.push.send(
            format_digest(
                run_tag=self.run_tag,
                opened=opened,
                period_w=pw,
                period_l=pl,
                period_pnl=p_dyn,
                cum_w=tw + mw,
                cum_l=tl + ml,
                cum_pnl=t_dyn + m_pnl,
                maker_w=mw,
                maker_l=ml,
                maker_pnl=m_pnl,
                live_summary=self._live_tg_summary(),
                stats_lines=stats_lines,
            )
        )

    async def _poll_loop(self) -> None:
        async with self._http() as cli:
            await self.hydrate_history(cli)
            tick = 0
            while not self.stop_event.is_set():
                await self._discover_and_sync_books(cli)
                if tick % 5 == 0:
                    await self._settle_windows(cli)
                tick += 1
                await asyncio.sleep(2.5)

    async def _tg_loop(self) -> None:
        if not self.tg.enabled:
            return
        async with self._http() as cli:
            if self.live is not None:
                ex = self.live.executor
                self.push.send(
                    format_startup(
                        self.run_tag,
                        self.catalog.specs,
                        collateral_usdc=ex.collateral_usdc,
                        available_usdc=ex.available_cash_for_sizing(),
                        live_stake_usdc=self.live.stake_usdc,
                    )
                )
            else:
                self.push.send(format_startup(self.run_tag, self.catalog.specs))
            await self.tg.worker_loop(cli, self.stop_event)

    @staticmethod
    def _checkpoint_wal_passive(db_path: Path) -> tuple[int, int, int] | None:
        if str(db_path) == ":memory:" or not db_path.exists():
            return None
        con = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            con.execute("PRAGMA busy_timeout=2000;")
            row = con.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
            return (int(row[0]), int(row[1]), int(row[2])) if row else None
        finally:
            con.close()

    async def _wal_checkpoint_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=60.0)
                break
            except TimeoutError:
                pass
            try:
                res = await asyncio.to_thread(self._checkpoint_wal_passive, self.db_path)
                if res is not None and res[1] > 4000:
                    LOG.debug(
                        "WAL passive checkpoint: busy=%d log=%d checkpointed=%d",
                        res[0],
                        res[1],
                        res[2],
                    )
            except Exception as exc:
                LOG.debug("WAL passive checkpoint skipped: %s", exc)

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self._poll_loop()),
            asyncio.create_task(self._run_binance_ws(BINANCE_SPOT_WS, False, "BinanceSpot")),
            asyncio.create_task(self._run_binance_perp_ticker()),
            asyncio.create_task(self._run_rtds_ws()),
            asyncio.create_task(self._run_coinbase_ws()),
            asyncio.create_task(self._run_clob_ws()),
            asyncio.create_task(self._decision_loop()),
            asyncio.create_task(self._wal_checkpoint_loop()),
        ]
        if self.tg.enabled:
            tasks.append(asyncio.create_task(self._tg_loop()))
        if self.live is not None:
            tasks.append(asyncio.create_task(self._live_maintain_loop()))
        await self.stop_event.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if getattr(self, "portfolio_live", None) is not None:
            await self.portfolio_live.wait_inflight_merges()
            self.portfolio_live.cancel_all_open_sync()
        if self.live is not None:
            self.live.close()
        self.series.flush_quiet(self.con)
        self.con.close()

    async def _live_maintain_loop(self) -> None:
        if self.live is None:
            return
        while not self.stop_event.is_set():
            try:
                await self.live.executor.refresh_collateral()
            except Exception as exc:
                LOG.warning("实盘余额刷新失败: %s", type(exc).__name__)
            try:
                redemptions = await self.live.redeem_due()
                for item in redemptions:
                    if item.get("redeemed"):
                        self.push.send(
                            format_live_redeem(
                                str(item.get("symbol") or ""),
                                self.live.executor.collateral_usdc,
                            )
                        )
            except Exception as exc:
                LOG.warning("实盘赎回失败: %s", type(exc).__name__)
            if getattr(self, "portfolio_live", None) is not None:
                try:
                    await self.portfolio_live.redeem_due()
                except Exception as exc:
                    LOG.warning("Portfolio 实盘赎回失败: %s", type(exc).__name__)
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=15.0)
            except TimeoutError:
                continue


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reactive strategy process. Paper by default; --execute --yes arms each strategy live flag."
    )
    parser.add_argument("--model-dir", type=Path, default=Path("data/reactive_models"))
    parser.add_argument(
        "--db", type=Path, default=Path("data/reactive_paper/reactive_paper.sqlite3")
    )
    parser.add_argument(
        "--proxy",
        type=str,
        default=None,
        help="HTTP proxy ONLY for this app (e.g. http://127.0.0.1:10819)",
    )
    parser.add_argument("--stake", type=float, default=10.0)
    parser.add_argument("--taker-min-ev", type=float, default=0.012)
    parser.add_argument("--maker-min-ev", type=float, default=0.035)
    parser.add_argument("--maker-5m-min-ev", type=float, default=0.055)
    parser.add_argument("--max-maker-fills", type=int, default=1)
    parser.add_argument(
        "--taker-entry-model", choices=("rolling", "closed", "closed-mid"), default="rolling"
    )
    parser.add_argument("--max-taker-entries", type=int, default=2)
    parser.add_argument(
        "--eth-taker-policy", choices=("baseline", "first-dyn", "first-hold"), default="first-hold"
    )
    parser.add_argument(
        "--strategies",
        type=Path,
        default=None,
        help="JSON strategy file. Omit to keep the built-in switches from the flags above.",
    )
    parser.add_argument("--telegram", action="store_true", help="Enable Telegram push")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to TG-only .env file (TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Master arm for strategy live flags. Does nothing unless --yes is also set.",
    )
    parser.add_argument("--yes", action="store_true", help="Confirm real-money orders.")
    parser.add_argument(
        "--trade-env",
        type=Path,
        default=None,
        help="Trading .env with POLYMARKET_PRIVATE_KEY. Not the Telegram file.",
    )
    parser.add_argument("--live-stake", type=float, default=10.0)
    parser.add_argument("--max-order-usdc", type=float, default=10.0)
    parser.add_argument("--daily-loss-limit", type=float, default=20.0)
    parser.add_argument("--min-cash-reserve", type=float, default=2.0)
    parser.add_argument(
        "--live-ledger",
        type=Path,
        default=None,
        help="Override the reactive live sqlite. Default sits next to the PreOpen book.",
    )
    parser.add_argument(
        "--live-retry",
        action="store_true",
        help="Re-quote a missed FAK order every 20s (off by default: live audit showed 0/3 on retries).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    proxy = args.proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    db = args.db
    if args.eth_taker_policy != "first-hold":
        db = db.with_stem(f"{db.stem}-{args.eth_taker_policy}")
    if args.taker_entry_model != "rolling":
        db = db.with_stem(f"{db.stem}-{args.taker_entry_model}")
    strategies: list[StrategySpec] | None = None
    strategies_path: Path | None = None
    if args.strategies is not None:
        try:
            strategies = load_strategies(args.strategies)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        strategies_path = args.strategies
    if args.execute:
        if not args.yes:
            raise SystemExit("实盘需要同时传入 --execute 和 --yes")
        if args.trade_env is None:
            raise SystemExit("实盘需要 --trade-env 指向交易凭证，不要用 Telegram 的 env 文件")
        trade_env = args.trade_env
        if strategies is None:
            strategies = default_strategies(
                stake_usd=args.stake,
                taker_min_ev=args.taker_min_ev,
                maker_min_ev=args.maker_min_ev,
                maker_5m_min_ev=args.maker_5m_min_ev,
                max_taker_entries=args.max_taker_entries,
                max_maker_fills=args.max_maker_fills,
                eth_entry_policy=args.eth_taker_policy,
                entry_model=args.taker_entry_model,
                arm_live=True,
            )
        strategies = with_live_arm(strategies, armed=True)
        assert_live_config(
            strategies,
            live_stake=args.live_stake,
            paper_stake=args.stake,
            max_order=args.max_order_usdc,
            min_reserve=args.min_cash_reserve,
            daily_loss=args.daily_loss_limit,
        )
        if proxy:
            os.environ.setdefault("HTTP_PROXY", proxy)
            os.environ.setdefault("HTTPS_PROXY", proxy)
    lock = ProcessLock(db.with_name(db.name + ".lock"))
    try:
        lock.acquire()
    except ProcessAlreadyRunning as exc:
        raise SystemExit(str(exc)) from None
    LOG.info("单例锁 %s", lock.path)
    loop: asyncio.AbstractEventLoop | None = None
    svc: ReactivePaperService | None = None
    live_broker: ReactiveLiveBroker | None = None
    try:
        if args.execute:
            ledger_path, reservation_path = default_live_paths(db)
            if args.live_ledger is not None:
                ledger_path = args.live_ledger
            live_broker = open_live_broker(
                ledger_path=ledger_path,
                reservation_path=reservation_path,
                trade_env=trade_env,
                stake_usdc=args.live_stake,
                max_order_usdc=args.max_order_usdc,
                daily_loss_limit_usdc=args.daily_loss_limit,
                min_cash_reserve_usdc=args.min_cash_reserve,
            )
            if live_broker.executor.hard_halted:
                raise SystemExit(live_broker.executor.hard_halt_reason or "实盘有未决订单")
            log_live_cash(live_broker)
        svc = ReactivePaperService(
            model_dir=args.model_dir,
            db_path=db,
            taker_entry_model=args.taker_entry_model,
            proxy=proxy,
            stake_usd=args.stake,
            taker_min_ev=args.taker_min_ev,
            maker_min_ev=args.maker_min_ev,
            maker_5m_min_ev=args.maker_5m_min_ev,
            max_maker_fills=args.max_maker_fills,
            max_taker_entries=args.max_taker_entries,
            eth_taker_policy=args.eth_taker_policy,
            telegram=args.telegram,
            env_file=args.env_file,
            strategies=strategies,
            strategies_path=strategies_path,
            arm_live=bool(args.execute),
            live=live_broker,
            live_retry_enabled=bool(args.live_retry),
        )

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        def _stop(*_: Any) -> None:
            svc.stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _stop)

        loop.run_until_complete(svc.run())
    finally:
        if svc is not None and svc.live is not None:
            svc.live.close()
        elif live_broker is not None:
            live_broker.close()
        if loop is not None:
            loop.close()
        lock.release()


if __name__ == "__main__":
    main()
