#!/usr/bin/env python3
"""Zero-risk live Reactive In-Play Paper Test Service v3 (`BTC 15m`, `ETH 15m`, `ETH 5m`).

STRICTLY READ-ONLY / PAPER MODE: zero wallet keys, zero private signing, zero real orders.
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
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import websockets

from predict.core.notify import AsyncTelegramNotifier
from predict.strategies.reactive_inplay import (
    MASystemConfig,
    ReactiveBundle,
    compute_asset_feature_frame,
    compute_ma_snapshot,
    load_reactive_bundle,
    polymarket_fee,
)
from scripts.live_series import SeriesRecorder, book_levels, ensure_series_schema
from scripts.reactive_framework import (
    BLACKOUT_HOURS_UTC,
    MAX_EV_THRESHOLD,
    P_MODEL_MIN,
    Input,
    Output,
    Push,
    build_strategy,
    encode_extra,
    ensure_extra_columns,
    merge_extra,
    taker_entry_signal,
    taker_threshold,
)
from scripts.reactive_framework import evaluate_dyn_exit as _evaluate_dyn_exit
from scripts.reactive_platform import (
    ProcessAlreadyRunning,
    ProcessLock,
    StrategyCatalog,
    StrategySpec,
    default_strategies,
    describe,
    load_strategies,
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

RUN_TAG = "v3.7"
BJT_TZ = timezone(timedelta(hours=8))

# v3.7 changes (causal momentum gating, 200 live trades backtest):
#
# Root cause: v3.6 all signals derived from CLOB price (ask → p_model → EV).
# Can't beat market by using market price as sole input (circular feedback).
#
# Fix: add INDEPENDENT momentum signals from market_ticks history (causal):
#  1. dp_model_60s: change in p_model over last ~60s, signed per bet direction
#     - Causal: only uses past ticks, no future data
#     - Independent: computed from repeated p_model samples, not immediate price
#     - Backtest effect: 72% wr on 75 trades (dp>-0.01), vs 36% wr on 106 without
#  2. ob_imb: orderbook imbalance, (yes_bid - (1-yes_ask)) / depth, signed
#     - Kill zone: ob_imb < -0.1 → 23% wr, strong skip signal
#     - Sweet zone: ob_imb > 0.1 → 70% wr
#
# Combo gate (dp > -0.01 AND ob > -0.1): 72% wr, sharpe=1.38, $66 PnL
# vs baseline (no gate): 50% wr, sharpe=0.4, $-9 PnL
# Entry rate: ~50% filtered, net PnL +$156 (avoid $-89 in kill zone, capture $+67 in sweet zone)
# Gate constants and the v3.7 decision live in scripts.reactive_framework.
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

SYMBOLS_BINANCE = ("BTCUSDT", "ETHUSDT")
# One process shares the feeds. Per-market switches live on StrategySpec.
# Built-in defaults: BTC 15m taker, ETH 15m taker, ETH 5m watch-only, maker off.

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
CLOB_WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
RTDS_WS_URL = "wss://ws-live-data.polymarket.com"
CL_SYM_MAP = {"btc/usd": "BTC", "eth/usd": "ETH"}
BINANCE_SPOT_WS = "wss://stream.binance.com:9443/stream?streams=btcusdt@kline_1s/ethusdt@kline_1s"
BINANCE_PERP_TICKER = "https://fapi.binance.com/fapi/v1/ticker/price"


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
    bids: list[tuple[float, float]] = field(default_factory=list)  # desc by price
    asks: list[tuple[float, float]] = field(default_factory=list)  # asc by price
    best_bid: float | None = None
    best_ask: float | None = None
    updated_ts: float = 0.0

    def set_full(
        self, bids_raw: list[dict[str, Any]], asks_raw: list[dict[str, Any]], ts: float
    ) -> None:
        bids = sorted(
            (
                (float(x["price"]), float(x["size"]))
                for x in bids_raw
                if float(x.get("size", 0)) > 0
            ),
            key=lambda t: t[0],
            reverse=True,
        )
        asks = sorted(
            (
                (float(x["price"]), float(x["size"]))
                for x in asks_raw
                if float(x.get("size", 0)) > 0
            ),
            key=lambda t: t[0],
        )
        self.bids = bids
        self.asks = asks
        self.best_bid = bids[0][0] if bids else None
        self.best_ask = asks[0][0] if asks else None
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
        if side.upper() == "BUY":
            lvl = {p: s for p, s in self.bids}
            if size <= 0:
                lvl.pop(price, None)
            else:
                lvl[price] = size
            self.bids = sorted(lvl.items(), key=lambda t: t[0], reverse=True)
        elif side.upper() == "SELL":
            lvl = {p: s for p, s in self.asks}
            if size <= 0:
                lvl.pop(price, None)
            else:
                lvl[price] = size
            self.asks = sorted(lvl.items(), key=lambda t: t[0])
        if best_bid is not None and best_bid > 0:
            self.best_bid = best_bid
        elif self.bids:
            self.best_bid = self.bids[0][0]
        if best_ask is not None and best_ask > 0:
            self.best_ask = best_ask
        elif self.asks:
            self.best_ask = self.asks[0][0]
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
    taker_fee_rate: float = 0.01
    spot_open: float | None = None
    open_source: str = "binance"
    last_ptb_check_ts: float = 0.0
    last_log_ts: float = 0.0
    last_trade_close_ts: float = 0.0
    pending_taker: bool = False
    taker_entries_count: int = 0
    open_taker_id: int | None = None
    open_taker_side: str | None = None
    open_taker_shares: float = 0.0
    open_taker_cost_px: float = 0.0
    open_taker_fill_ts: float = 0.0
    open_taker_peak_net_bid: float | None = None
    open_taker_entry_ma: float | None = None
    open_taker_entry_source: str = ""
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
    maker_fills_count: int = 0
    maker_last_fill_side: str | None = None
    maker_last_fill_px: float | None = None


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
        self.chainlink_1s: dict[str, dict[int, float]] = {"BTC": {}, "ETH": {}}
        self.basis_ema: dict[str, float] = {}
        self.spot_msg_count = 0
        self.perp_msg_count = 0
        self.clob_msg_count = 0
        self.rtds_msg_count = 0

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

    def _rolling_60s_bar(
        self, buckets_1s: dict[int, list[float]], fallback_price: float, now_sec: int
    ) -> list[float]:
        vals = [buckets_1s[s] for s in range(now_sec - 59, now_sec + 1) if s in buckets_1s]
        if not vals:
            return [fallback_price, fallback_price, fallback_price, fallback_price, 1e-6, 0.5e-6]
        o = vals[0][0]
        h = max(v[1] for v in vals)
        low = min(v[2] for v in vals)
        c = vals[-1][3]
        vol = sum(v[4] for v in vals)
        tb = sum(v[5] for v in vals)
        return [o, h, low, c, max(vol, 1e-9), max(tb, 0.0)]

    def build_live_pair_frames(self, now_sec: int) -> tuple[pd.DataFrame, pd.DataFrame] | None:
        """Build 600-row aligned DataFrames for BTC and ETH ending with live rolling-60s bar."""
        cur_min = (now_sec // 60) * 60
        out: dict[str, pd.DataFrame] = {}
        for sym in SYMBOLS_BINANCE:
            sp_b = self.spot_bars[sym]
            pp_b = self.perp_bars[sym]
            keys = sorted(k for k in sp_b if k < cur_min and k in pp_b)[-599:]
            if len(keys) < 300:
                return None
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
            live_pp = self._rolling_60s_bar(self.perp_1s[sym], pp_now, now_sec)
            # Ensure latest close reflects latest tick even if 1s gap
            live_sp[3] = sp_now
            live_sp[1] = max(live_sp[1], sp_now)
            live_sp[2] = min(live_sp[2], sp_now)
            live_pp[3] = pp_now
            rows.append(live_sp + live_pp)
            ts_list.append(cur_min)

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
            out[sym] = pd.DataFrame(rows, columns=cols, index=idx)
        return out["BTCUSDT"], out["ETHUSDT"]

    def get_asset_d_slope_5s(self, sym_short: str, now_sec: int) -> float:
        """Compute causal 5s EMA slope inflection for a specific spot symbol."""
        sym = f"{sym_short}USDT"
        s1 = self.spot_1s.get(sym, {})
        if len(s1) < 120:
            return 0.0
        prices = []
        last_p = self.last_spot.get(sym, 0.0)
        for s in range(now_sec - 300, now_sec + 1):
            if s in s1:
                last_p = s1[s][3]
            if last_p > 0:
                prices.append(last_p)
        if len(prices) < 60:
            return 0.0
        ser = pd.Series(prices, dtype=float)
        r1 = np.log(ser / ser.shift(1))
        v5m = max(float(r1.std()), 1e-6)
        ema5 = ser.ewm(span=5, adjust=False).mean()
        s5 = (np.log(ema5 / ema5.shift(1)) / v5m).clip(-6.0, 6.0)
        if len(s5) >= 5 and pd.notna(s5.iloc[-1]) and pd.notna(s5.iloc[-4]):
            return float(np.clip(s5.iloc[-1] - s5.iloc[-4], -6.0, 6.0))
        return 0.0

    def compute_1s_micro_telemetry(self, now_sec: int) -> tuple[float, float]:
        """Compute live telemetry (eth_d_slope_5s, btc_tbi_15s) strictly causally."""
        eth_d_slope_5s = self.get_asset_d_slope_5s("ETH", now_sec)

        # BTC 15s spot taker buy imbalance
        btc_tbi_15s = 0.0
        s1_btc = self.spot_1s["BTCUSDT"]
        tot_v = 0.0
        tot_tb = 0.0
        for s in range(now_sec - 14, now_sec + 1):
            rec = s1_btc.get(s)
            if rec is not None:
                tot_v += rec[4]
                tot_tb += rec[5]
        if tot_v > 0:
            btc_tbi_15s = float(np.clip(2.0 * tot_tb / tot_v - 1.0, -1.0, 1.0))
        return eth_d_slope_5s, btc_tbi_15s


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=20.0)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("PRAGMA synchronous=NORMAL;")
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
    cols_m = {r[1] for r in con.execute("PRAGMA table_info(maker_orders)").fetchall()}
    if "run_tag" not in cols_m:
        con.execute("ALTER TABLE maker_orders ADD COLUMN run_tag TEXT")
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
        eth_taker_policy: str = "baseline",
        taker_entry_model: str = "rolling",
        telegram: bool = False,
        env_file: Path | None = None,
        strategies: list[StrategySpec] | None = None,
        strategies_path: Path | None = None,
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
            RUN_TAG if eth_taker_policy == "baseline" else f"{RUN_TAG}-{eth_taker_policy}"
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
        )
        self.catalog = StrategyCatalog(specs, strategies_path)
        self._bundle_miss: set[tuple[str, int]] = set()
        self.bundles: dict[tuple[str, int], ReactiveBundle] = {
            spec.market: load_reactive_bundle(model_dir, spec.symbol.lower(), spec.horizon_min)
            for spec in specs
        }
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
        self.tg = AsyncTelegramNotifier(
            enabled=telegram,
            env_path=env_file,
            enable_status_card=False,
        )
        self.push = Push(self.tg.enqueue)
        self._strategy_objs: dict[tuple[str, int], Any] = {}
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
            LOG.info("策略已重载 %s", describe(self.catalog.specs))
        elif self.catalog.last_error and self.catalog.last_error != before:
            LOG.warning("策略文件未采用: %s", self.catalog.last_error)

    def _stake_label(self) -> str:
        stakes = {spec.stake_usd for spec in self.catalog.specs if spec.enabled}
        if len(stakes) == 1:
            return f"${next(iter(stakes)):.0f}"
        if not stakes:
            return "无启用策略"
        return "分策略"

    def _ensure_bundle(self, symbol: str, horizon_min: int) -> bool:
        key = (symbol, horizon_min)
        if key in self.bundles:
            return True
        if key in self._bundle_miss:
            return False
        try:
            self.bundles[key] = load_reactive_bundle(self.model_dir, symbol.lower(), horizon_min)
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

    def _decision_specs(self) -> list[StrategySpec]:
        specs = list(self.catalog.specs)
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
            "Hydrated 720m history | BTC=%.2f ETH=%.2f | proxy=%s",
            self.feed.last_spot["BTCUSDT"],
            self.feed.last_spot["ETHUSDT"],
            self.proxy or "DIRECT",
        )
        self.series.flush_quiet(self.con)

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
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                LOG.warning("%s WS reconnect (%s)", name, exc)
                await asyncio.sleep(2.0)

    async def _run_binance_perp_ticker(self) -> None:
        """fapi last price ~1 Hz. fstream WS connects via yecaoyun but never delivers frames."""
        while not self.stop_event.is_set():
            try:
                async with self._http() as cli:
                    LOG.info("Connected BinancePerp REST ticker")
                    while not self.stop_event.is_set():
                        ts_fallback = int(time.time() * 1000)
                        for sym in SYMBOLS_BINANCE:
                            r = await cli.get(BINANCE_PERP_TICKER, params={"symbol": sym})
                            r.raise_for_status()
                            d = r.json()
                            price = float(d["price"])
                            ts_ms = int(d.get("time") or ts_fallback)
                            self.series.record_perp(sym, price, ts_ms)
                            self.feed.ingest_last_price(sym, True, price, ts_ms)
                        await asyncio.sleep(1.0)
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
                    max_queue=128,
                ) as ws:
                    await ws.send(json.dumps({"assets_ids": toks, "type": "market"}))
                    LOG.info("Subscribed CLOB WS for %d tokens", len(toks))
                    last_ping = time.monotonic()
                    last_data = time.monotonic()
                    while not self.stop_event.is_set() and not self.ws_resub_event.is_set():
                        now_mono = time.monotonic()
                        if now_mono - last_data >= 30.0:
                            LOG.warning("CLOB WS silent 30s, reconnecting")
                            break
                        if now_mono - last_ping >= 10.0:
                            await ws.send("PING")
                            last_ping = now_mono
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        if not raw:
                            continue
                        last_data = time.monotonic()
                        if raw == "PONG":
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
                                if aid:
                                    lad = self.books.setdefault(aid, OrderbookLadder())
                                    lad.set_full(
                                        item.get("bids") or [], item.get("asks") or [], now_ts
                                    )
                                    self.feed.clob_msg_count += 1
                            elif ev_type == "price_change":
                                for ch in item.get("price_changes") or []:
                                    aid = str(ch.get("asset_id") or "")
                                    if aid:
                                        lad = self.books.setdefault(aid, OrderbookLadder())
                                        bb = float(ch["best_bid"]) if ch.get("best_bid") else None
                                        ba = float(ch["best_ask"]) if ch.get("best_ask") else None
                                        lad.apply_delta(
                                            str(ch.get("side") or ""),
                                            float(ch["price"]),
                                            float(ch["size"]),
                                            bb,
                                            ba,
                                            now_ts,
                                        )
                                        self.feed.clob_msg_count += 1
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
        for spec in self.catalog.specs:
            if not spec.enabled:
                continue
            sym, h_min = spec.symbol, spec.horizon_min
            if not self._ensure_bundle(sym, h_min):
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
                                    "exit_triggered, exit_reason, extra_json FROM taker_trades "
                                    "WHERE slug=? ORDER BY id",
                                    (slug,),
                                ).fetchall()
                                w.taker_entries_count = len(t_hist)
                                w.taker_stopped_out = any(
                                    isinstance(r[6], str) and "止损" in r[6] for r in t_hist
                                )
                                for (
                                    tid_r,
                                    t_side,
                                    t_sh,
                                    t_cost,
                                    t_ts,
                                    t_ex,
                                    _,
                                    t_extra_json,
                                ) in reversed(t_hist):
                                    if not t_ex and t_sh and t_cost:
                                        w.open_taker_id = int(tid_r)
                                        w.open_taker_side = str(t_side)
                                        w.open_taker_shares = float(t_sh)
                                        w.open_taker_cost_px = float(t_cost) / float(t_sh)
                                        w.open_taker_fill_ts = float(t_ts or now_f)
                                        w.open_taker_peak_net_bid = None
                                        w.open_taker_entry_ma = None
                                        w.open_taker_entry_source = ""
                                        if t_extra_json:
                                            try:
                                                parsed_extra = json.loads(str(t_extra_json))
                                            except json.JSONDecodeError:
                                                parsed_extra = None
                                            if isinstance(parsed_extra, dict):
                                                w.open_taker_entry_source = str(
                                                    parsed_extra.get("entry_source") or ""
                                                )
                                                raw_ma = parsed_extra.get("ma_touched_value")
                                                try:
                                                    ma_val = (
                                                        float(raw_ma)
                                                        if raw_ma is not None
                                                        else None
                                                    )
                                                except (TypeError, ValueError):
                                                    ma_val = None
                                                if ma_val is not None and math.isfinite(ma_val):
                                                    w.open_taker_entry_ma = ma_val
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
            except Exception as exc:
                LOG.debug("CLOB /books sync failed: %s", exc)

    def _v3_tg_stats(
        self,
    ) -> tuple[tuple[int, int, float, float], tuple[int, int, float, dict[str, float]]]:
        t_row = self.con.execute(
            """
            SELECT
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(COALESCE(exit_pnl_usd, hold_pnl_usd)), 0.0),
                COALESCE(SUM(hold_pnl_usd), 0.0)
            FROM taker_trades
            WHERE run_tag=? AND settled=1
            """,
            (self.run_tag,),
        ).fetchone()
        m_row = self.con.execute(
            """
            SELECT
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) > 0 THEN 1 ELSE 0 END),
                SUM(CASE WHEN COALESCE(exit_pnl_usd, hold_pnl_usd) <= 0 THEN 1 ELSE 0 END),
                COALESCE(SUM(COALESCE(exit_pnl_usd, hold_pnl_usd)), 0.0)
            FROM maker_orders
            WHERE run_tag=? AND settled=1 AND status='FILLED'
            """,
            (self.run_tag,),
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
            "SELECT slug, symbol, horizon_min, start_epoch, end_epoch "
            "FROM windows WHERE up_won IS NULL AND end_epoch <= ?",
            (now_ep - 10,),
        ).fetchall()
        for slug, sym, h_min, start_ep, end_ep in rows:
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
                self.con.commit()
                w_active = self.windows.get((sym, h_min))
                if w_active is not None and w_active.slug == slug:
                    w_active.open_taker_id = None
                    w_active.open_taker_side = None
                    w_active.open_taker_fill_ts = 0.0
                    w_active.open_taker_peak_net_bid = None
                    w_active.open_taker_entry_ma = None
                    w_active.open_taker_entry_source = ""
                outcome = "UP" if up_won == 1 else "DOWN"
                LOG.info("Settled %s -> %s", slug, outcome)
                if t_rows or m_fill_n:
                    win_lbl = _fmt_win_bjt(sym, h_min, start_ep)
                    round_pnl = t_dyn_pnl + m_pnl_tot
                    round_w = t_win + m_win
                    round_l = t_loss + m_loss
                    icon = "✅" if round_pnl >= 0.0 else "❌"
                    parts: list[str] = []
                    if t_rows:
                        parts.append(f"吃单 {t_win}胜{t_loss}负 ${t_dyn_pnl:+.2f}")
                    if m_fill_n:
                        parts.append(f"挂单 {m_win}胜{m_loss}负 ${m_pnl_tot:+.2f}")
                    (tw, tl, t_cum, _), (mw, ml, m_cum, _) = self._v3_tg_stats()
                    tot_w, tot_l, tot_pnl = tw + mw, tl + ml, t_cum + m_cum
                    self.tg.enqueue(
                        f"{icon} 结算 [{win_lbl}] → {_side_cn(outcome)} | "
                        f"本局 {round_w}胜{round_l}负 ${round_pnl:+.2f}\n"
                        f"明细: {' · '.join(parts)}\n"
                        f"📊 累计({self.run_tag}): {tot_w}胜{tot_l}负 ${tot_pnl:+.2f} "
                        f"(吃单 {tw}胜{tl}负 ${t_cum:+.2f} | 挂单 {mw}胜{ml}负 ${m_cum:+.2f})"
                    )
            except Exception as exc:
                LOG.debug("Settle error %s: %s", slug, exc)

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
            lad = self.books.get(token_id)
            vwap, _, spent = walk_asks_usd(lad.asks if lad else [], stake)
            min_fill = min(5.0, stake * 0.5)
            if vwap is None or spent < min_fill or not (0.22 <= vwap <= 0.78):
                LOG.info(
                    "[TAKER SKIP-1.2s] %s %s no depth/oob after 1.2s (vwap=%s spent=%.2f)",
                    w.slug,
                    side,
                    vwap,
                    spent,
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
                return
            fresh = self.latest_taker.get((w.symbol, w.horizon_min))
            if fresh is not None and fresh[0] != w.slug:
                return
            if fresh is not None:
                p_mm_now = fresh[1] if side == "UP" else (1.0 - fresh[1])
                p_mod_now = fresh[2] if side == "UP" else (1.0 - fresh[2])
            else:
                p_mm_now, p_mod_now = p_mm, p_mod
            realized_ev = p_mod_now - cost_px
            entry_source = str((extra or {}).get("entry_source") or "")
            if entry_source == "ma_bounce":
                raw_ev_min = (extra or {}).get("ev_guard_min", -0.02)
                try:
                    min_realized_ev = float(raw_ev_min)
                except (TypeError, ValueError):
                    min_realized_ev = -0.02
                if not math.isfinite(min_realized_ev):
                    min_realized_ev = -0.02
            else:
                min_realized_ev = 0.008
            if not math.isfinite(realized_ev) or realized_ev < min_realized_ev:
                LOG.info(
                    "[TAKER SKIP-SLIP] %s %s | ask=%.1fc->vwap=%.2fc "
                    "p_mod=%.1fc->%.1fc real_EV=%+.2fc < %+.2fc",
                    w.slug,
                    side,
                    ask_t0 * 100,
                    vwap * 100,
                    p_mod * 100,
                    p_mod_now * 100,
                    realized_ev * 100,
                    min_realized_ev * 100,
                )
                return
            shares = spent / cost_px
            cur = self.con.execute(
                """
                INSERT INTO taker_trades(
                    slug, symbol, horizon_min, side, trigger_ts, secs_to_end_entry,
                    p_mm_entry, p_model_entry, ask_t0, ev_t0, fill_ts, fill_px_1200ms,
                    fill_shares, fill_cost_usd, slip_1200ms_c, eth_d_slope_5s, btc_tbi_15s,
                    run_tag, extra_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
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
            raw_ma = (extra or {}).get("ma_touched_value")
            try:
                parsed_ma = float(raw_ma) if raw_ma is not None else None
            except (TypeError, ValueError):
                parsed_ma = None
            w.open_taker_entry_ma = (
                parsed_ma if (parsed_ma is not None and math.isfinite(parsed_ma)) else None
            )
            w.open_taker_entry_source = entry_source
            w.open_taker_peak_net_bid = None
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
            self.push.send(
                f"⚡ [{win_lbl}] 吃单 {_side_cn(side)} @{vwap * 100:.1f}c "
                f"(${spent:.0f} · EV{realized_ev * 100:+.1f}c)",
                extra,
            )
        finally:
            w.pending_taker = False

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
            if w.open_taker_id == trade_id:
                w.open_taker_id = None
                w.open_taker_side = None
                w.open_taker_fill_ts = 0.0
                w.open_taker_peak_net_bid = None
                w.open_taker_entry_ma = None
                w.open_taker_entry_source = ""
            w.last_trade_close_ts = time.time()
            if "止损" in reason_cn:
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
            ex_icon = "✅" if exit_pnl >= 0.0 else "🛡️"
            self.tg.enqueue(
                f"🔄 [{win_lbl}] 提前{reason_cn} {ex_icon} ${exit_pnl:+.2f} "
                f"(@{bid_vwap * 100:.1f}c出)"
            )
        finally:
            w.pending_taker = False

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
            ex_icon = "✅" if exit_pnl >= 0.0 else "🛡️"
            self.tg.enqueue(
                f"🔄 [{win_lbl}] 挂单{reason_cn} {ex_icon} ${exit_pnl:+.2f} "
                f"(@{bid_vwap * 100:.1f}c出)"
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
                self.push.send(
                    f"📌 [{win_lbl}] 挂单成交 {_side_cn(mo['side'])} @{lim * 100:.1f}c "
                    f"(${stake:.0f} · EV{ev_fill * 100:+.1f}c)",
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
        if out.halt:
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
                    w.pending_taker = True
                    tok = w.yes_token_id if intent.side == "UP" else w.no_token_id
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
                            merge_extra(out.extra, intent.extra),
                        )
                    )
            else:
                w.taker_sig_side = None
                w.taker_sig_streak = 0
                w.taker_exit_reason = None
                w.taker_exit_streak = 0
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
                        limit_px, p_model_post, ev_post, notional_usd, run_tag, extra_json
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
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
                    "extra": extra,
                }
        else:
            w.maker_sig_side = None
            w.maker_sig_streak = 0
        return False

    async def _decision_loop(self) -> None:
        while not self.stop_event.is_set():
            self._refresh_strategies()
            t_start = time.perf_counter()
            now_ts = time.time()
            now_sec = int(now_ts)
            if (now_ts - self.start_ts) < 65.0:
                self.series.flush_quiet(self.con)
                await asyncio.sleep(1.0)
                continue
            frames = self.feed.build_live_pair_frames(now_sec)
            if frames is not None:
                btc_df, eth_df = frames
                v_btc, a_btc, v_eth, a_eth = await asyncio.to_thread(
                    self._compute_pair_features, btc_df, eth_df
                )
                d_s5, b_tbi = self.feed.compute_1s_micro_telemetry(now_sec)
                sym_slopes = {
                    "BTC": self.feed.get_asset_d_slope_5s("BTC", now_sec),
                    "ETH": d_s5,
                }

                preds: dict[tuple[str, int], tuple[float, float, float, float]] = {}
                for spec in self._decision_specs():
                    sym, h_min = spec.symbol, spec.horizon_min
                    run_taker = spec.enabled and spec.taker
                    run_maker = spec.enabled and spec.maker
                    w = self.windows.get((sym, h_min))
                    if w is None or w.spot_open is None:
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
                    if not self._ensure_bundle(sym, h_min):
                        continue
                    secs_left = w.end_epoch - now_ts
                    if secs_left < 20.0 or secs_left > (h_min * 60 - 15.0):
                        continue
                    y_lad = self.books.get(w.yes_token_id)
                    n_lad = self.books.get(w.no_token_id)
                    if not y_lad or not n_lad or y_lad.best_bid is None or y_lad.best_ask is None:
                        continue

                    v_row = v_btc[-1] if sym == "BTC" else v_eth[-1]
                    a_row = a_btc[-1] if sym == "BTC" else a_eth[-1]
                    spot_now = self.feed.get_live_oracle_spot(sym, now_ts)
                    spot_eval, secs_eval = self.feed.get_twap_eval_state(
                        sym, w.end_epoch, now_ts, spot_now
                    )
                    p_bs, p_mm, p_mod_raw = self.bundles[(sym, h_min)].predict_point(
                        v_row,
                        a_row,
                        spot_now=spot_eval,
                        spot_open=w.spot_open,
                        secs_to_end=secs_eval,
                    )
                    p_entry = _calibrate_live_prob(p_mod_raw, h_min)
                    preds[(sym, h_min)] = (p_bs, p_mm, p_mod_raw, p_entry)

                    mid_y = 0.5 * (y_lad.best_bid + y_lad.best_ask)
                    taker_mm, taker_p = p_mm, p_entry
                    if run_taker and spec.entry_model != "rolling":
                        # 末行是滚动线。两币上一根自然分钟线必须同时闭合。
                        minute = now_sec // 60 * 60 - 60
                        aligned = btc_df.index.equals(eth_df.index)
                        if aligned and btc_df.index[-2].timestamp() == minute:
                            vol, alpha = (v_btc, a_btc) if sym == "BTC" else (v_eth, a_eth)
                            taker_mm, taker_p = closed_taker_probability(
                                self.bundles[(sym, h_min)], vol[-2], alpha[-2],
                                spot_eval, w.spot_open, secs_eval,
                                mid_y if spec.entry_model == "closed-mid" else None,
                            )
                        else:
                            taker_p = math.nan
                    self.latest_taker[(sym, h_min)] = (w.slug, taker_mm, taker_p)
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
                    dp_up, ob_up = _compute_causal_momentum(self.con, w.slug, now_ts, "UP")
                    dp_dn, ob_dn = _compute_causal_momentum(self.con, w.slug, now_ts, "DOWN")
                    taker_net_bid = (
                        self._net_bid(taker_tok, w.open_taker_shares, w.taker_fee_rate)
                        if w.open_taker_id is not None
                        else None
                    )
                    if (
                        w.open_taker_id is not None
                        and taker_net_bid is not None
                        and math.isfinite(taker_net_bid)
                    ):
                        if (
                            w.open_taker_peak_net_bid is None
                            or taker_net_bid > w.open_taker_peak_net_bid
                        ):
                            w.open_taker_peak_net_bid = taker_net_bid
                    sym_df = btc_df if sym == "BTC" else eth_df
                    ma_cfg = MASystemConfig.from_extra(h_min, spec.extra, symbol=sym)
                    ma_snap = compute_ma_snapshot(
                        sym_df,
                        spot_now=spot_now,
                        slope_5s=d_s5_sym,
                        ret3_bps=ret3_sym,
                        horizon_min=h_min,
                        config=ma_cfg,
                        last_row_is_live=True,
                    )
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
                        taker_net_bid=taker_net_bid,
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
                            **ma_snap.to_extra_dict(),
                            "open_taker_peak_net_bid": w.open_taker_peak_net_bid,
                            "open_taker_entry_ma": w.open_taker_entry_ma,
                            "open_taker_entry_source": w.open_taker_entry_source,
                        },
                    )
                    try:
                        out = self._strategy_for(spec).decide(data)
                    except Exception:
                        LOG.warning("strategy %s failed", spec.name, exc_info=True)
                        out = Output()
                    if now_ts - w.last_log_ts >= 10.0:
                        w.last_log_ts = now_ts
                        self.con.execute(
                            """
                            INSERT INTO market_ticks(
                                ts, slug, symbol, horizon_min, secs_to_end, spot_now,
                                p_bs_rt, p_mm_rt, p_model, yes_bid, yes_ask, no_bid, no_ask,
                                mid_yes, spread_c, lambda_mm, eth_d_slope_5s, btc_tbi_15s,
                                extra_json
                            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                            """,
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
                            ),
                        )
                        self.con.commit()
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
                            extra=dict(out.extra),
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

                self._update_open_makers(preds, sym_slopes, now_sec)

            if now_ts - self.last_digest_ts >= 1800.0:
                self.last_digest_ts = now_ts
                self._log_digest()

            self.series.flush_quiet(self.con)
            elapsed = time.perf_counter() - t_start
            await asyncio.sleep(max(0.15, 1.0 - elapsed))

    def _log_digest(self) -> None:
        (tw, tl, t_dyn, t_hold), (mw, ml, m_pnl, by_sym) = self._v3_tg_stats()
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
            "SELECT AVG(lambda_mm) FROM market_ticks WHERE lambda_mm BETWEEN -1.0 AND 2.0"
        ).fetchone()[0]
        b_btc = self.feed.basis_ema.get("BTC")
        b_eth = self.feed.basis_ema.get("ETH")
        basis_str = (
            f"BTC={b_btc:+.1f}/ETH={b_eth:+.2f}"
            if b_btc is not None and b_eth is not None
            else "n/a"
        )
        LOG.info(
            "[HEARTBEAT %s] ws=(sp=%d pp=%d clob=%d rtds=%d) basis=(%s) lam_mm=%s | "
            "TAKER n=%d w/l=%d/%d dyn=$%+.2f hold=$%+.2f avg_slip=%+.2fc | "
            "MAKER post=%d fill=%d w/l=%d/%d pnl=$%+.2f",
            self.run_tag,
            self.feed.spot_msg_count,
            self.feed.perp_msg_count,
            self.feed.clob_msg_count,
            self.feed.rtds_msg_count,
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
        )
        tot_w, tot_l = tw + mw, tl + ml
        tot_pnl = t_dyn + m_pnl
        m_parts = [f"{k} ${v:+.2f}" for k, v in sorted(by_sym.items())]
        m_detail = f" ({' · '.join(m_parts)})" if m_parts else ""
        icon = "📈" if tot_pnl >= 0.0 else "📉"
        self.tg.enqueue(
            f"📊 30m 战报 ({self.run_tag} · 单笔{self._stake_label()})\n"
            f"{icon} 总战绩: {tot_w}胜{tot_l}负 | 净盈亏 ${tot_pnl:+.2f}\n"
            f"⚡ 吃单: {tw}胜{tl}负 | Dyn ${t_dyn:+.2f} (死拿 ${t_hold:+.2f})\n"
            f"📌 挂单: {mw}胜{ml}负 | ${m_pnl:+.2f}{m_detail}"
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
            self.tg.enqueue(
                f"🚀 测试盘{self.run_tag}启动 (只读·无实盘)\n"
                f"{describe(self.catalog.specs)} | TWAP-60s对齐"
            )
            await self.tg.worker_loop(cli, self.stop_event)

    async def run(self) -> None:
        tasks = [
            asyncio.create_task(self._poll_loop()),
            asyncio.create_task(self._run_binance_ws(BINANCE_SPOT_WS, False, "BinanceSpot")),
            asyncio.create_task(self._run_binance_perp_ticker()),
            asyncio.create_task(self._run_rtds_ws()),
            asyncio.create_task(self._run_clob_ws()),
            asyncio.create_task(self._decision_loop()),
        ]
        if self.tg.enabled:
            tasks.append(asyncio.create_task(self._tg_loop()))
        await self.stop_event.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only Reactive In-Play Paper Test Service")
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
        "--eth-taker-policy", choices=("baseline", "first-dyn", "first-hold"), default="baseline"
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
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    proxy = args.proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    db = args.db
    if args.eth_taker_policy != "baseline":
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
    lock = ProcessLock(db.with_name(db.name + ".lock"))
    try:
        lock.acquire()
    except ProcessAlreadyRunning as exc:
        raise SystemExit(str(exc)) from None
    LOG.info("单例锁 %s", lock.path)
    loop: asyncio.AbstractEventLoop | None = None
    try:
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
        )

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        def _stop(*_: Any) -> None:
            svc.stop_event.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, _stop)

        loop.run_until_complete(svc.run())
    finally:
        if loop is not None:
            loop.close()
        lock.release()


if __name__ == "__main__":
    main()
