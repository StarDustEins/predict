"""Read-only live Paper Trader for ``preopen-alpha-5m`` (ETH & BTC 5m Up/Down).

Connects strictly to PUBLIC feeds (zero private keys, zero order signing):
- Binance REST + WS (``kline_1m``) for 1m history & real-time forming bar
- Polymarket RTDS WS (``crypto_prices_chainlink`` + ``crypto_prices_twap_sixty``)
- Polymarket Gamma API for market discovery, exact ``feeSchedule.rate``, and settlement
- Polymarket CLOB WS + REST ``/book`` for live multi-level orderbooks

Evaluates every 5-minute window once at ``T-1.8s ~ T-1.0s`` (strictly enforcing
``secs_before_open >= 1.0s``), persists every snapshot/decision/settlement to SQLite
and JSONL, and writes a live ``status.json`` heartbeat.

Usage:
    uv run python -m predict.strategies.preopen_alpha.paper --duration-hours 24
    uv run python -m predict.strategies.preopen_alpha.paper --report-only
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import logging
import math
import os
import signal
import sqlite3
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import websockets
from websockets.exceptions import ConnectionClosed

from .events import macro_event_status
from .execution import DepthLevel, all_in_unit_cost
from .inplay import (
    BarWindowArrays,
    InPlayPreOpenPosition,
    InPlayTailConfig,
    InPlayTailEngine,
    PerpWindowArrays,
    load_inplay_model,
)
from .model import MIN_WARMUP_1M_BARS, latest_preopen_features, load_model, predict_tilt_dict
from .notify import (
    AsyncTelegramNotifier,
    fmt_bjt,
    format_inplay_settlement_msg,
    format_inplay_trigger_msg,
    format_preopen_decision_msg,
    format_preopen_settlement_msg,
)
from .strategy import PreOpenAlpha5mStrategy, PreOpenDecision, PreOpenOrderbookSnapshot

BINANCE_REST = "https://api.binance.com/api/v3/klines"
BINANCE_WS = "wss://stream.binance.com:443/stream"
BINANCE_FAPI_REST = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FAPI_MARKET_WS = "wss://fstream.binance.com/market/stream"
BINANCE_FAPI_PUBLIC_WS = "wss://fstream.binance.com/public/stream"
GAMMA_MARKET_URL = "https://gamma-api.polymarket.com/markets/slug/{slug}"
CLOB_BOOK_URL = "https://clob.polymarket.com/book"
CLOB_WS = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
RTDS_WS = "wss://ws-live-data.polymarket.com"

CHAINLINK_TOPIC = "crypto_prices_chainlink"
TWAP60_TOPIC = "crypto_prices_twap_sixty"

SYMBOL_META: dict[str, dict[str, Any]] = {
    "ETH": {
        "binance": "ETHUSDT",
        "stream": "ethusdt@kline_1m",
        "book_stream": "ethusdt@bookTicker",
        "slug_prefix": "eth-updown-5m",
        "chainlink": "eth/usd",
        "default_fee": 0.01,
    },
    "BTC": {
        "binance": "BTCUSDT",
        "stream": "btcusdt@kline_1m",
        "book_stream": "btcusdt@bookTicker",
        "slug_prefix": "btc-updown-5m",
        "chainlink": "btc/usd",
        "default_fee": 0.05,
    },
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "preopen_paper"
BAR_BUFFER_SIZE = 1750
BAR_5M_VOL_BUFFER = 2100
PERP_BAR_BUFFER_SIZE = 120

LOG = logging.getLogger("preopen_paper")


def _utc_iso(ts: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=UTC).isoformat()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


@dataclass
class MarketMeta:
    symbol: str
    slug: str
    start_epoch: int
    end_epoch: int
    condition_id: str
    up_token: str
    down_token: str
    fee_rate: float
    min_shares: float
    tick_size: float


@dataclass
class LiveBook:
    bids: dict[float, float] = field(default_factory=dict)
    asks: dict[float, float] = field(default_factory=dict)
    updated_ms: int = 0

    def apply_snapshot(self, raw_bids: list[dict], raw_asks: list[dict], now_ms: int) -> None:
        self.bids = {
            float(lv["price"]): float(lv["size"])
            for lv in raw_bids
            if float(lv.get("size", 0.0)) > 0.0 and float(lv.get("price", 0.0)) > 0.0
        }
        self.asks = {
            float(lv["price"]): float(lv["size"])
            for lv in raw_asks
            if float(lv.get("size", 0.0)) > 0.0 and float(lv.get("price", 0.0)) > 0.0
        }
        self.updated_ms = now_ms

    def apply_delta(self, side: str, price: float, size: float, now_ms: int) -> None:
        side_up = side.upper()
        target = self.bids if side_up == "BUY" else self.asks
        if size <= 0.0:
            target.pop(price, None)
        else:
            target[price] = size
        self.updated_ms = now_ms

    def best_bid(self) -> float | None:
        return max(self.bids) if self.bids else None

    def best_ask(self) -> float | None:
        return min(self.asks) if self.asks else None

    def ask_levels(self, limit: int = 12) -> tuple[DepthLevel, ...]:
        return tuple(
            DepthLevel(price=px, size=sz)
            for px, sz in sorted(self.asks.items())[:limit]
            if sz > 0.0
        )

    def bid_levels(self, limit: int = 12) -> tuple[DepthLevel, ...]:
        return tuple(
            DepthLevel(price=px, size=sz)
            for px, sz in sorted(self.bids.items(), reverse=True)[:limit]
            if sz > 0.0
        )


@dataclass
class PricePoint:
    value: float
    feed_ms: int
    recv_ms: int


class BookTickerTracker:
    """Bounded rolling L1 Microprice & Cont-Kukanov-Stoikov (2014) OFI tracker (telemetry-only)."""

    def __init__(self, max_window_ms: int = 35_000) -> None:
        self._max_window_ms = int(max_window_ms)
        self._events: deque[tuple[int, float, float]] = deque()
        self.bid: float = 0.0
        self.bid_qty: float = 0.0
        self.ask: float = 0.0
        self.ask_qty: float = 0.0
        self.recv_ms: int = 0

    def update(self, bid: float, bid_qty: float, ask: float, ask_qty: float, now_ms: int) -> None:
        if bid <= 0.0 or ask <= 0.0 or bid_qty < 0.0 or ask_qty < 0.0:
            return
        if self.recv_ms > 0:
            if bid > self.bid:
                e_bid = bid_qty
            elif bid == self.bid:
                e_bid = bid_qty - self.bid_qty
            else:
                e_bid = -self.bid_qty

            if ask < self.ask:
                e_ask = -ask_qty
            elif ask == self.ask:
                e_ask = -(ask_qty - self.ask_qty)
            else:
                e_ask = self.ask_qty

            ofi_delta = e_bid + e_ask
            abs_delta = abs(e_bid) + abs(e_ask)
            if abs_delta > 0.0:
                self._events.append((now_ms, ofi_delta, abs_delta))

        self.bid = bid
        self.bid_qty = bid_qty
        self.ask = ask
        self.ask_qty = ask_qty
        self.recv_ms = now_ms

        cutoff = now_ms - self._max_window_ms
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    def snapshot(self, now_ms: int) -> dict[str, float | int] | None:
        if self.recv_ms <= 0 or self.bid <= 0.0 or self.ask <= 0.0:
            return None
        mid = 0.5 * (self.bid + self.ask)
        tot_q = self.bid_qty + self.ask_qty
        l1_imb = (self.bid_qty - self.ask_qty) / tot_q if tot_q > 0.0 else 0.0
        micro = (self.bid * self.ask_qty + self.ask * self.bid_qty) / tot_q if tot_q > 0.0 else mid
        micro_dev_bps = 10000.0 * (micro - mid) / mid if mid > 0.0 else 0.0
        spread_bps = 10000.0 * (self.ask - self.bid) / mid if mid > 0.0 else 0.0

        c10 = now_ms - 10_000
        c30 = now_ms - 30_000
        ofi10 = 0.0
        abs10 = 0.0
        ofi30 = 0.0
        abs30 = 0.0
        n30 = 0
        for ts_ms, d_ofi, d_abs in self._events:
            if ts_ms >= c30:
                ofi30 += d_ofi
                abs30 += d_abs
                n30 += 1
                if ts_ms >= c10:
                    ofi10 += d_ofi
                    abs10 += d_abs

        return {
            "bid": self.bid,
            "ask": self.ask,
            "bid_qty": round(self.bid_qty, 5),
            "ask_qty": round(self.ask_qty, 5),
            "spread_bps": round(spread_bps, 3),
            "l1_imb": round(l1_imb, 4),
            "micro_dev_bps": round(micro_dev_bps, 4),
            "ofi_10s_raw": round(ofi10, 4),
            "ofi_10s_norm": round(ofi10 / abs10, 4) if abs10 > 0.0 else 0.0,
            "ofi_30s_raw": round(ofi30, 4),
            "ofi_30s_norm": round(ofi30 / abs30, 4) if abs30 > 0.0 else 0.0,
            "n_ticks_30s": n30,
            "age_ms": max(0, now_ms - self.recv_ms),
        }


def _clob_microstructure_snapshot(
    up_book: LiveBook | None,
    dn_book: LiveBook | None,
) -> dict[str, float | None]:
    """Compute non-invasive Polymarket CLOB L1/L2 depth imbalance & microprice telemetry."""
    if up_book is None or dn_book is None:
        return {}
    ub = up_book.best_bid()
    ua = up_book.best_ask()
    db = dn_book.best_bid()
    da = dn_book.best_ask()
    if ub is None or ua is None or db is None or da is None:
        return {}
    ub_sz = float(up_book.bids.get(ub, 0.0))
    ua_sz = float(up_book.asks.get(ua, 0.0))
    db_sz = float(dn_book.bids.get(db, 0.0))
    da_sz = float(dn_book.asks.get(da, 0.0))

    up_l1_tot = ub_sz + ua_sz
    dn_l1_tot = db_sz + da_sz
    up_l1_imb = (ub_sz - ua_sz) / up_l1_tot if up_l1_tot > 0.0 else 0.0
    dn_l1_imb = (db_sz - da_sz) / dn_l1_tot if dn_l1_tot > 0.0 else 0.0
    micro_up = (ub * ua_sz + ua * ub_sz) / up_l1_tot if up_l1_tot > 0.0 else 0.5 * (ub + ua)

    up_b5 = sum(lv.size for lv in up_book.bid_levels(5))
    dn_b5 = sum(lv.size for lv in dn_book.bid_levels(5))
    up_a5 = sum(lv.size for lv in up_book.ask_levels(5))
    dn_a5 = sum(lv.size for lv in dn_book.ask_levels(5))
    b5_tot = up_b5 + dn_b5
    a5_tot = up_a5 + dn_a5
    return {
        "overround": round((ua + da) - 1.0, 4),
        "up_spread": round(ua - ub, 4),
        "dn_spread": round(da - db, 4),
        "up_l1_bid_sz": round(ub_sz, 2),
        "up_l1_ask_sz": round(ua_sz, 2),
        "dn_l1_bid_sz": round(db_sz, 2),
        "dn_l1_ask_sz": round(da_sz, 2),
        "up_l1_imb": round(up_l1_imb, 4),
        "dn_l1_imb": round(dn_l1_imb, 4),
        "microprice_up": round(micro_up, 5),
        "micro_minus_mid_up": round(micro_up - 0.5 * (ub + ua), 5),
        "bid_depth5_imb": round((up_b5 - dn_b5) / b5_tot, 4) if b5_tot > 0.0 else 0.0,
        "ask_depth5_imb": round((dn_a5 - up_a5) / a5_tot, 4) if a5_tot > 0.0 else 0.0,
    }


def _effective_top_price(
    levels: list[tuple[float, float]],
    *,
    min_notional: float = 15.0,
) -> float | None:
    """Return the first price level where cumulative notional >= ``min_notional`` (dust filter)."""
    if not levels:
        return None
    cum_usdc = 0.0
    last_px = levels[0][0]
    for px, sz in levels:
        if px <= 0.0 or sz <= 0.0:
            continue
        last_px = px
        cum_usdc += px * sz
        if cum_usdc >= min_notional:
            return px
    return last_px


def _effective_prior_up(
    up_book: LiveBook | None,
    dn_book: LiveBook | None,
    *,
    min_notional: float = 15.0,
) -> tuple[float | None, dict[str, float]]:
    """Compute v7.1-Clean dust-filtered effective mid blended 50/50 with L1 microprice."""
    if up_book is None:
        return None, {}
    raw_bid = up_book.best_bid()
    raw_ask = up_book.best_ask()
    if raw_bid is None or raw_ask is None:
        return None, {}
    raw_mid = 0.5 * (raw_bid + raw_ask)

    bid_sorted = sorted(up_book.bids.items(), key=lambda kv: kv[0], reverse=True)
    ask_sorted = sorted(up_book.asks.items(), key=lambda kv: kv[0])
    eff_bid = _effective_top_price(bid_sorted, min_notional=min_notional) or raw_bid
    eff_ask = _effective_top_price(ask_sorted, min_notional=min_notional) or raw_ask
    eff_mid = 0.5 * (eff_bid + eff_ask)

    clob_m = _clob_microstructure_snapshot(up_book, dn_book)
    micro_up = clob_m.get("microprice_up")
    if micro_up is None or not math.isfinite(float(micro_up)):
        micro_val = eff_mid
    else:
        micro_val = float(micro_up)

    blended = min(max(0.5 * eff_mid + 0.5 * micro_val, 0.001), 0.999)
    return blended, {
        "raw_mid_up": round(raw_mid, 5),
        "eff_up_bid": round(eff_bid, 4),
        "eff_up_ask": round(eff_ask, 4),
        "eff_mid_up": round(eff_mid, 5),
        "microprice_up": round(micro_val, 5),
        "blended_prior_up": round(blended, 5),
    }


def _early_window_confidence(
    secs_before_open: float,
    *,
    trigger_secs: float = 45.0,
    early_cutoff_secs: float = 20.0,
    early_min_mult: float = 0.80,
    early_max_mult: float = 0.95,
) -> float:
    """Smooth early-window stake confidence ramp: 0.80x@T-45s -> 0.95x@T-20s -> 1.00x<=T-20s."""
    if secs_before_open <= early_cutoff_secs or trigger_secs <= early_cutoff_secs:
        return 1.0
    frac = (secs_before_open - early_cutoff_secs) / max(trigger_secs - early_cutoff_secs, 1e-6)
    frac = min(max(frac, 0.0), 1.0)
    return early_max_mult - frac * (early_max_mult - early_min_mult)


def _dual_l1_opposed(
    side: str,
    clob_micro: dict[str, float | None],
    perp_ofi: dict[str, float | int] | None,
    *,
    clob_thresh: float = 0.70,
    perp_thresh: float = 0.50,
) -> tuple[bool, float | None, float | None]:
    """Return True when BOTH Polymarket CLOB L1 and Binance Perp L1 strongly oppose ``side``."""
    if not clob_micro or not perp_ofi:
        return False, None, None
    perp_imb_raw = perp_ofi.get("l1_imb")
    if perp_imb_raw is None:
        return False, None, None
    perp_imb = float(perp_imb_raw)
    if side == "YES":
        clob_raw = clob_micro.get("up_l1_imb")
        if clob_raw is None:
            return False, None, None
        opp_clob = -float(clob_raw)
        opp_perp = -perp_imb
    else:
        clob_raw = clob_micro.get("dn_l1_imb")
        if clob_raw is None:
            return False, None, None
        opp_clob = -float(clob_raw)
        opp_perp = perp_imb
    blocked = opp_clob > clob_thresh and opp_perp > perp_thresh
    return blocked, round(opp_clob, 4), round(opp_perp, 4)


class PaperStore:
    """SQLite persistence for every evaluated window, simulated fill, and official settlement."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = db_path
        self.conn = sqlite3.connect(str(db_path), timeout=15.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS paper_windows (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                evaluated_at TEXT NOT NULL,
                secs_before_open REAL NOT NULL,
                fee_rate REAL NOT NULL,
                up_bid REAL,
                up_ask REAL,
                down_bid REAL,
                down_ask REAL,
                p_prior REAL,
                alpha_tilt REAL,
                p_model REAL,
                p_lead REAL,
                cl_live REAL,
                cl_twap60 REAL,
                cl_lag_secs REAL,
                headstart_source TEXT,
                action TEXT NOT NULL,
                side TEXT,
                regime TEXT,
                ask_price REAL,
                avg_fill_price REAL,
                limit_price REAL,
                shares REAL,
                stake_usdc REAL,
                expected_ev REAL,
                skip_reason TEXT,
                up_won INTEGER,
                won INTEGER,
                pnl_usdc REAL,
                settled_at TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_paper_unsettled
                ON paper_windows(settled_at, end_epoch);
            CREATE INDEX IF NOT EXISTS idx_paper_symbol
                ON paper_windows(symbol, start_epoch);
            CREATE TABLE IF NOT EXISTS inplay_shadow_trades (
                slug TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                start_epoch INTEGER NOT NULL,
                end_epoch INTEGER NOT NULL,
                triggered_at TEXT NOT NULL,
                secs_left REAL NOT NULL,
                module TEXT NOT NULL,
                lead_side TEXT NOT NULL,
                z_v3 REAL NOT NULL,
                z_30m REAL NOT NULL,
                p_cl_gauss REAL NOT NULL,
                p_lgbm REAL NOT NULL,
                p_final REAL NOT NULL,
                rev_ask REAL,
                hold_bid REAL,
                expected_ev REAL,
                salvage_side TEXT,
                salvage_shares REAL,
                salvage_avg_bid REAL,
                salvage_net_proceeds REAL,
                snipe_side TEXT,
                snipe_shares REAL,
                snipe_stake_usdc REAL,
                snipe_avg_price REAL,
                snipe_unit_cost REAL,
                fee_rate REAL NOT NULL,
                feature_us REAL NOT NULL,
                lgbm_us REAL NOT NULL,
                total_compute_us REAL NOT NULL,
                clob_age_ms INTEGER,
                perp_age_ms INTEGER,
                chainlink_age_ms INTEGER,
                up_won INTEGER,
                snipe_won INTEGER,
                salvage_delta_pnl REAL,
                snipe_pnl REAL,
                total_inplay_pnl REAL,
                settled_at TEXT,
                payload_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_inplay_unsettled
                ON inplay_shadow_trades(settled_at, end_epoch);
            """
        )
        self.conn.commit()

    def has_evaluated(self, slug: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM paper_windows WHERE slug = ?",
            (slug,),
        ).fetchone()
        return row is not None

    def record_window(self, row: dict[str, Any]) -> bool:
        cols = [
            "slug",
            "symbol",
            "start_epoch",
            "end_epoch",
            "evaluated_at",
            "secs_before_open",
            "fee_rate",
            "up_bid",
            "up_ask",
            "down_bid",
            "down_ask",
            "p_prior",
            "alpha_tilt",
            "p_model",
            "p_lead",
            "cl_live",
            "cl_twap60",
            "cl_lag_secs",
            "headstart_source",
            "action",
            "side",
            "regime",
            "ask_price",
            "avg_fill_price",
            "limit_price",
            "shares",
            "stake_usdc",
            "expected_ev",
            "skip_reason",
            "payload_json",
        ]
        placeholders = ",".join("?" for _ in cols)
        with self.conn:
            cur = self.conn.execute(
                f"INSERT OR IGNORE INTO paper_windows ({','.join(cols)}) VALUES ({placeholders})",
                [row.get(c) for c in cols],
            )
        return cur.rowcount == 1

    def unsettled_windows(self, now_epoch: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT slug, symbol, start_epoch, end_epoch, action, side,
                   ask_price, avg_fill_price, shares, stake_usdc, fee_rate,
                   p_model, payload_json
            FROM paper_windows
            WHERE settled_at IS NULL AND end_epoch + 10 <= ?
            ORDER BY end_epoch ASC
            """,
            (now_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_window(
        self,
        slug: str,
        *,
        up_won: bool,
        won: int | None,
        pnl_usdc: float | None,
    ) -> None:
        with self.conn:
            self.conn.execute(
                """
                UPDATE paper_windows
                SET up_won = ?, won = ?, pnl_usdc = ?, settled_at = ?
                WHERE slug = ? AND settled_at IS NULL
                """,
                (int(up_won), won, pnl_usdc, _utc_iso(), slug),
            )

    def summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM paper_windows ORDER BY start_epoch ASC, symbol ASC"
            ).fetchall()
        ]
        by_symbol: dict[str, Any] = {}
        symbols = sorted({r["symbol"] for r in rows})
        for sym in symbols:
            sub = [r for r in rows if r["symbol"] == sym]
            trades = [r for r in sub if r["action"] == "TRADE"]
            settled_trades = [r for r in trades if r["settled_at"] is not None]
            settled_all = [r for r in sub if r["settled_at"] is not None]

            total_stake = sum(float(r["stake_usdc"] or 0.0) for r in settled_trades)
            total_pnl = sum(float(r["pnl_usdc"] or 0.0) for r in settled_trades)
            wins = sum(int(r["won"] or 0) for r in settled_trades)
            n_st = len(settled_trades)

            # Equity drawdown
            cum = 0.0
            peak = 0.0
            max_dd = 0.0
            for r in settled_trades:
                cum += float(r["pnl_usdc"] or 0.0)
                peak = max(peak, cum)
                max_dd = min(max_dd, cum - peak)

            # Spread & cost diagnostics
            spreads = [
                0.5
                * (
                    (float(r["up_ask"]) - float(r["up_bid"]))
                    + (float(r["down_ask"]) - float(r["down_bid"]))
                )
                for r in sub
                if r["up_ask"] is not None
                and r["up_bid"] is not None
                and r["down_ask"] is not None
                and r["down_bid"] is not None
            ]
            unit_costs = [
                all_in_unit_cost(float(r["avg_fill_price"]), float(r["fee_rate"]))
                for r in settled_trades
                if r["avg_fill_price"] is not None
            ]
            avg_cost = float(np.mean(unit_costs)) if unit_costs else 0.0
            wr = wins / n_st if n_st > 0 else 0.0
            z_vs_cost = (
                (wr - avg_cost) / math.sqrt(max(avg_cost * (1.0 - avg_cost), 1e-6) / n_st)
                if n_st > 0 and 0.0 < avg_cost < 1.0
                else 0.0
            )

            skips: dict[str, int] = {}
            for r in sub:
                if r["action"] != "TRADE":
                    key = r["skip_reason"] or "unknown"
                    skips[key] = skips.get(key, 0) + 1

            regimes: dict[str, Any] = {}
            for reg in ("contrarian", "neutral", "aligned"):
                rs = [r for r in settled_trades if r["regime"] == reg]
                if rs:
                    r_stake = sum(float(x["stake_usdc"] or 0.0) for x in rs)
                    r_pnl = sum(float(x["pnl_usdc"] or 0.0) for x in rs)
                    r_wins = sum(int(x["won"] or 0) for x in rs)
                    regimes[reg] = {
                        "trades": len(rs),
                        "win_rate": round(r_wins / len(rs), 4),
                        "roi": round(r_pnl / r_stake, 4) if r_stake > 0 else 0.0,
                        "pnl_usdc": round(r_pnl, 4),
                        "avg_ask": round(float(np.mean([float(x["ask_price"]) for x in rs])), 4),
                    }

            trade_stakes = [
                float(r["stake_usdc"]) for r in trades if r["stake_usdc"] is not None
            ]
            entry_secs = [
                float(r["secs_before_open"])
                for r in trades
                if r["secs_before_open"] is not None
            ]
            by_symbol[sym] = {
                "windows_evaluated": len(sub),
                "windows_settled": len(settled_all),
                "trades_total": len(trades),
                "trades_settled": n_st,
                "trades_pending": len(trades) - n_st,
                "coverage": round(len(trades) / len(sub), 4) if sub else 0.0,
                "wins": wins,
                "win_rate": round(wr, 4),
                "avg_unit_cost": round(avg_cost, 4),
                "avg_spread": round(float(np.mean(spreads)), 4) if spreads else None,
                "avg_stake_usdc": (
                    round(float(np.mean(trade_stakes)), 2) if trade_stakes else None
                ),
                "min_stake_usdc": round(min(trade_stakes), 2) if trade_stakes else None,
                "max_stake_usdc": round(max(trade_stakes), 2) if trade_stakes else None,
                "avg_entry_secs": (
                    round(float(np.mean(entry_secs)), 1) if entry_secs else None
                ),
                "total_stake_usdc": round(total_stake, 4),
                "total_pnl_usdc": round(total_pnl, 4),
                "roi": round(total_pnl / total_stake, 4) if total_stake > 0 else 0.0,
                "max_drawdown_usdc": round(max_dd, 4),
                "z_vs_cost": round(z_vs_cost, 3),
                "regimes": regimes,
                "skip_counts": skips,
            }

        return {
            "total_windows": len(rows),
            "by_symbol": by_symbol,
            "inplay_shadow": self.inplay_summary(),
        }

    def get_preopen_trade(self, slug: str) -> InPlayPreOpenPosition | None:
        row = self.conn.execute(
            """
            SELECT side, shares, stake_usdc, avg_fill_price, ask_price
            FROM paper_windows
            WHERE slug = ? AND action = 'TRADE'
            """,
            (slug,),
        ).fetchone()
        if row is None or not row["side"] or not row["shares"]:
            return None
        return InPlayPreOpenPosition(
            side=str(row["side"]),  # type: ignore[arg-type]
            shares=float(row["shares"]),
            stake_usdc=float(row["stake_usdc"] or 0.0),
            avg_price=float(row["avg_fill_price"] or row["ask_price"] or 0.5),
        )

    def has_inplay_trade(self, slug: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM inplay_shadow_trades WHERE slug = ?",
            (slug,),
        ).fetchone()
        return row is not None

    def record_inplay_trade(self, row: dict[str, Any]) -> bool:
        cols = [
            "slug",
            "symbol",
            "start_epoch",
            "end_epoch",
            "triggered_at",
            "secs_left",
            "module",
            "lead_side",
            "z_v3",
            "z_30m",
            "p_cl_gauss",
            "p_lgbm",
            "p_final",
            "rev_ask",
            "hold_bid",
            "expected_ev",
            "salvage_side",
            "salvage_shares",
            "salvage_avg_bid",
            "salvage_net_proceeds",
            "snipe_side",
            "snipe_shares",
            "snipe_stake_usdc",
            "snipe_avg_price",
            "snipe_unit_cost",
            "fee_rate",
            "feature_us",
            "lgbm_us",
            "total_compute_us",
            "clob_age_ms",
            "perp_age_ms",
            "chainlink_age_ms",
            "payload_json",
        ]
        placeholders = ",".join("?" for _ in cols)
        with self.conn:
            cur = self.conn.execute(
                f"INSERT OR IGNORE INTO inplay_shadow_trades ({','.join(cols)}) "
                f"VALUES ({placeholders})",
                [row.get(c) for c in cols],
            )
        return cur.rowcount == 1

    def unsettled_inplay_trades(self, now_epoch: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT * FROM inplay_shadow_trades
            WHERE settled_at IS NULL AND end_epoch + 10 <= ?
            ORDER BY end_epoch ASC
            """,
            (now_epoch,),
        ).fetchall()
        return [dict(r) for r in rows]

    def settle_inplay_trade(
        self,
        slug: str,
        *,
        up_won: bool,
        snipe_won: int | None,
        salvage_delta_pnl: float,
        snipe_pnl: float,
    ) -> None:
        total = round(salvage_delta_pnl + snipe_pnl, 4)
        with self.conn:
            self.conn.execute(
                """
                UPDATE inplay_shadow_trades
                SET up_won = ?, snipe_won = ?, salvage_delta_pnl = ?, snipe_pnl = ?,
                    total_inplay_pnl = ?, settled_at = ?
                WHERE slug = ? AND settled_at IS NULL
                """,
                (
                    int(up_won),
                    snipe_won,
                    round(salvage_delta_pnl, 4),
                    round(snipe_pnl, 4),
                    total,
                    _utc_iso(),
                    slug,
                ),
            )

    def inplay_summary(self) -> dict[str, Any]:
        rows = [
            dict(r)
            for r in self.conn.execute(
                "SELECT * FROM inplay_shadow_trades ORDER BY start_epoch ASC"
            ).fetchall()
        ]
        if not rows:
            return {"total": 0, "module_a": {}, "module_b": {}, "latency_us": {}}

        def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
            settled = [r for r in sub if r["settled_at"] is not None]
            snipes = [r for r in settled if r["snipe_won"] is not None]
            wins = sum(int(r["snipe_won"] or 0) for r in snipes)
            return {
                "triggered": len(sub),
                "settled": len(settled),
                "snipe_wins": wins,
                "snipe_losses": len(snipes) - wins,
                "snipe_win_rate": round(wins / len(snipes), 4) if snipes else 0.0,
                "salvage_delta_pnl": round(
                    sum(float(r["salvage_delta_pnl"] or 0.0) for r in settled), 4
                ),
                "snipe_pnl": round(sum(float(r["snipe_pnl"] or 0.0) for r in settled), 4),
                "total_pnl": round(sum(float(r["total_inplay_pnl"] or 0.0) for r in settled), 4),
            }

        comp = [float(r["total_compute_us"]) for r in rows if r["total_compute_us"] is not None]
        return {
            "total": len(rows),
            "module_a": _agg([r for r in rows if r["module"] == "MODULE_A"]),
            "module_b": _agg([r for r in rows if r["module"] == "MODULE_B"]),
            "latency_us": {
                "p50_compute_us": round(float(np.percentile(comp, 50)), 1) if comp else None,
                "p95_compute_us": round(float(np.percentile(comp, 95)), 1) if comp else None,
            },
        }

    def close(self) -> None:
        self.conn.close()


def _kline_row_to_dict(row: list[Any]) -> dict[str, Any]:
    return {
        "open_time": pd.to_datetime(int(row[0]), unit="ms", utc=True),
        "open": float(row[1]),
        "high": float(row[2]),
        "low": float(row[3]),
        "close": float(row[4]),
        "volume": float(row[5]),
        "close_time": pd.to_datetime(int(row[6]), unit="ms", utc=True),
        "quote_volume": float(row[7]),
        "trades": int(row[8]),
        "taker_buy_base": float(row[9]),
        "taker_buy_quote": float(row[10]),
    }


def _parse_e18(raw: str) -> float | None:
    if not raw or not raw.isdigit():
        return None
    return int(raw) / 1e18


def _has_kline_gap(
    df: pd.DataFrame | None,
    *,
    expected_last_ts: pd.Timestamp | None = None,
    min_rows: int = 0,
    max_step_secs: float = 65.0,
) -> bool:
    """Return True if a 1m kline buffer is too short, stale, or has an interior gap."""
    if df is None or df.empty or len(df) < min_rows or "open_time" not in df.columns:
        return True
    ts = pd.to_datetime(df["open_time"], utc=True)
    if len(ts) >= 2:
        diffs = ts.diff().dt.total_seconds().iloc[1:]
        if diffs.isna().any() or float(diffs.max()) > max_step_secs:
            return True
    if expected_last_ts is not None:
        lag = (expected_last_ts - ts.iloc[-1]).total_seconds()
        if lag > max_step_secs:
            return True
    return False


class PreOpenPaperRunner:
    """Async live paper trader scanning ETH & BTC 5m markets inside [T-45s, T-1s] (v7.1-Clean)."""

    def __init__(
        self,
        *,
        symbols: list[str],
        data_dir: Path,
        duration_hours: float = 24.0,
        stake_usdc: float = 10.0,
        sizing_mode: str = "dynamic",
        min_stake_mult: float = 0.40,
        max_stake_mult: float = 2.20,
        max_order_usdc: float | None = None,
        min_ev: float = 0.02,
        min_ask: float = 0.25,
        max_ask: float = 0.66,
        max_vol_shock: float | None = 0.80,
        trigger_secs: float = 45.0,
        early_confirm_cutoff_secs: float = 20.0,
        min_secs_before_open: float = 1.0,
        scan_interval_secs: float = 1.5,
        confirm_scans: int = 2,
        instant_ev: float = 0.045,
        dust_min_notional: float = 15.0,
        btc_opp_mult: float = 0.65,
        use_bayesian: bool = False,
        use_kelly: bool = False,
        allow_contrarian: bool = False,
        virtual_cash: float = 1000.0,
        enable_inplay_shadow: bool = False,
        enable_inplay_module_a: bool = True,
        enable_inplay_module_b: bool = True,
        inplay_snipe_usdc: float = 10.0,
        enable_telegram: bool = False,
        telegram_include_skips: bool = False,
        telegram_env_file: Path | None = None,
    ) -> None:
        self.symbols = [s.upper() for s in symbols]
        for sym in self.symbols:
            if sym not in SYMBOL_META:
                raise ValueError(f"不支持的标的: {sym}，可选 {sorted(SYMBOL_META)}")
        if min_secs_before_open < 1.0:
            raise ValueError("min_secs_before_open 必须 >= 1.0s")
        if trigger_secs < min_secs_before_open + 0.2:
            raise ValueError("trigger_secs 必须比 min_secs_before_open 至少大 0.2s")
        if trigger_secs > 60.0:
            raise ValueError("trigger_secs 不能超过 60.0s")
        if not (0.0 < min_ask < max_ask < 1.0):
            raise ValueError("min_ask / max_ask 必须满足 0 < min_ask < max_ask < 1")

        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.duration_secs = float(duration_hours) * 3600.0 if duration_hours > 0 else 0.0
        self.stake_usdc = float(stake_usdc)
        self.sizing_mode = "kelly" if use_kelly else str(sizing_mode)
        self.min_stake_mult = float(min_stake_mult)
        self.max_stake_mult = float(max_stake_mult)
        self.trigger_secs = float(trigger_secs)
        self.early_confirm_cutoff_secs = float(early_confirm_cutoff_secs)
        self.min_secs_before_open = float(min_secs_before_open)
        self.scan_interval_secs = max(float(scan_interval_secs), 0.25)
        self.confirm_scans = max(int(confirm_scans), 1)
        self.instant_ev = float(instant_ev)
        self.min_ask = float(min_ask)
        self.max_ask = float(max_ask)
        self.max_vol_shock = None if max_vol_shock is None else float(max_vol_shock)
        self.dust_min_notional = float(dust_min_notional)
        self.btc_opp_mult = float(btc_opp_mult)
        self.allow_contrarian = bool(allow_contrarian)
        self.virtual_cash = float(virtual_cash)
        self.enable_inplay_shadow = bool(enable_inplay_shadow)
        self.enable_inplay_module_a = bool(enable_inplay_module_a)
        self.enable_inplay_module_b = bool(enable_inplay_module_b)
        self.inplay_snipe_usdc = float(inplay_snipe_usdc)
        self.telegram_include_skips = bool(telegram_include_skips)
        self.notifier = AsyncTelegramNotifier(
            enabled=bool(enable_telegram),
            env_path=telegram_env_file,
        )
        if enable_telegram and not self.notifier.enabled:
            LOG.warning(
                "已启用 --telegram，但未找到 TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID，已降级关闭。"
            )

        self.store = PaperStore(self.data_dir / "paper.sqlite3")
        self.decisions_path = self.data_dir / "decisions.jsonl"
        self.status_path = self.data_dir / "status.json"

        max_ord = (
            float(max_order_usdc)
            if max_order_usdc is not None
            else max(self.stake_usdc * self.max_stake_mult, self.stake_usdc, 22.0)
        )
        self.max_order_usdc = max_ord
        self.strategies: dict[str, PreOpenAlpha5mStrategy] = {}
        self.models: dict[str, dict[str, Any]] = {}
        self.inplay_models: dict[str, dict[str, Any]] = {}
        self.inplay_engines: dict[str, InPlayTailEngine] = {}
        for sym in self.symbols:
            model = load_model(sym)
            self.models[sym] = model
            self.strategies[sym] = PreOpenAlpha5mStrategy(
                symbol=sym,
                fee_rate=SYMBOL_META[sym]["default_fee"],
                min_secs_before_open=self.min_secs_before_open,
                max_secs_before_open=max(self.trigger_secs + 1.0, 60.0),
                min_ev=min_ev,
                min_ask=self.min_ask,
                max_ask=self.max_ask,
                max_vol_shock=self.max_vol_shock,
                sizing_mode=self.sizing_mode,  # type: ignore[arg-type]
                fixed_stake_usdc=self.stake_usdc,
                dynamic_min_mult=self.min_stake_mult,
                dynamic_max_mult=self.max_stake_mult,
                max_order_usdc=max_ord,
                use_kelly=use_kelly,
                use_bayesian=use_bayesian,
                allow_contrarian=self.allow_contrarian,
                model=model,
            )
            if self.enable_inplay_shadow:
                imodel = load_inplay_model(sym)
                self.inplay_models[sym] = imodel
                icfg = InPlayTailConfig(
                    enable_module_a=self.enable_inplay_module_a,
                    enable_module_b=self.enable_inplay_module_b,
                    snipe_stake_usdc=self.inplay_snipe_usdc,
                    max_snipe_usdc=max(self.inplay_snipe_usdc, 15.0),
                )
                self.inplay_engines[sym] = InPlayTailEngine(
                    sym,
                    model=imodel,
                    config=icfg,
                    fee_rate=SYMBOL_META[sym]["default_fee"],
                )

        # Shared live state
        self.bars: dict[str, pd.DataFrame] = {}
        self.bars_5m_close: dict[str, dict[int, float]] = {s: {} for s in self.symbols}
        self.partial_bars: dict[str, dict[str, Any]] = {}
        self.binance_last_ms: dict[str, int] = {}
        self.perp_bars: dict[str, pd.DataFrame] = {}
        self.partial_perp_bars: dict[str, dict[str, Any]] = {}
        self.perp_last_ms: dict[str, int] = {}
        self.spot_book_mid: dict[str, PricePoint] = {}
        self.perp_book_mid: dict[str, PricePoint] = {}
        self.spot_ofi: dict[str, BookTickerTracker] = {s: BookTickerTracker() for s in self.symbols}
        self.perp_ofi: dict[str, BookTickerTracker] = {s: BookTickerTracker() for s in self.symbols}
        self.chainlink_spot: dict[str, PricePoint] = {}
        self.chainlink_twap60: dict[str, PricePoint] = {}
        self.cl_open_ref: dict[tuple[str, int], tuple[float, bool]] = {}
        self._cl_open_ref_err: dict[tuple[str, int], int] = {}
        self.cl_twap_1s: dict[tuple[str, int], dict[int, float]] = {}
        self.spot_cl_basis_ema: dict[str, float] = {}
        self._inplay_wakeup = asyncio.Event()
        self._inplay_last_eval_mono: dict[str, float] = {}
        self._inplay_last_watch_mono: dict[tuple[str, int], float] = {}
        self._inplay_bar_cache: dict[
            tuple[str, int], tuple[BarWindowArrays, PerpWindowArrays, bool]
        ] = {}
        self._inplay_compute_samples_us: deque[float] = deque(maxlen=500)
        self.inplay_last_status: dict[str, dict[str, Any]] = {}
        self.markets: dict[tuple[str, int], MarketMeta] = {}
        self.books: dict[str, LiveBook] = {}
        self.clob_alive_ms: int = 0
        self.clob_tokens_changed = asyncio.Event()
        self._subscribed_tokens: set[str] = set()
        self._stop_event = asyncio.Event()
        self._scan_state: dict[tuple[str, int], dict[str, Any]] = {}
        self._last_backfill_mono: dict[str, float] = {}
        meta_path = self.data_dir / "run_meta.json"
        if meta_path.exists() and self.duration_secs > 0:
            try:
                saved = json.loads(meta_path.read_text(encoding="utf-8"))
                self.started_at = float(saved["started_at"])
                self.deadline_at = float(saved["deadline_at"])
            except Exception:
                self.started_at = time.time()
                self.deadline_at = self.started_at + self.duration_secs
        else:
            self.started_at = time.time()
            self.deadline_at = (
                self.started_at + self.duration_secs if self.duration_secs > 0 else float("inf")
            )
            if self.duration_secs > 0:
                _atomic_write_json(
                    meta_path,
                    {
                        "started_at": self.started_at,
                        "started_at_iso": _utc_iso(self.started_at),
                        "deadline_at": self.deadline_at,
                        "deadline_at_iso": _utc_iso(self.deadline_at),
                        "duration_hours": duration_hours,
                    },
                )
        self.accepting_new = time.time() < self.deadline_at
        self.last_decisions: dict[str, dict[str, Any]] = {}

    def _record_5m_close_from_1m(self, sym: str, bar: dict[str, Any]) -> None:
        ts = pd.Timestamp(bar["open_time"])
        if ts.minute % 5 == 4:
            end_epoch = int(ts.timestamp()) + 60
            buf = self.bars_5m_close[sym]
            buf[end_epoch] = float(bar["close"])
            if len(buf) > BAR_5M_VOL_BUFFER + 64:
                for old_k in sorted(buf)[:-BAR_5M_VOL_BUFFER]:
                    buf.pop(old_k, None)

    def _vol_7d_5m(
        self,
        sym: str,
        target_epoch: int,
        current_close: float | None = None,
    ) -> float | None:
        buf = self.bars_5m_close.get(sym)
        if not buf:
            return None
        items = [(ep, px) for ep, px in sorted(buf.items()) if ep < target_epoch]
        if current_close is not None and math.isfinite(current_close) and current_close > 0.0:
            items.append((target_epoch, float(current_close)))
        if len(items) < 289:
            return None
        closes = np.array([px for _, px in items[-2017:]], dtype=float)
        r5 = np.diff(np.log(np.maximum(closes, 1e-12)))
        if len(r5) < 288:
            return None
        val = float(np.std(r5, ddof=1))
        return val if math.isfinite(val) and val > 0.0 else None

    async def bootstrap_symbol_klines(
        self,
        http: httpx.AsyncClient,
        sym: str,
        *,
        reason: str = "预热",
    ) -> None:
        """Fetch >= 1,750 closed 1m bars + 7-day 5m baseline + 120 Perp 1m bars for one symbol."""
        now_ms = int(time.time() * 1000)
        binance_sym = SYMBOL_META[sym]["binance"]
        # Two pages (950 + 1000 = 1950m) -> ~1949 closed bars, plenty for 1440m rolling medians
        end_ms = now_ms
        page2_start = end_ms - 1000 * 60_000
        page1_start = page2_start - 950 * 60_000
        rows: list[list[Any]] = []
        for start_q, end_q in ((page1_start, page2_start - 1), (page2_start, end_ms)):
            resp = await http.get(
                BINANCE_REST,
                params={
                    "symbol": binance_sym,
                    "interval": "1m",
                    "startTime": start_q,
                    "endTime": end_q,
                    "limit": 1000,
                },
            )
            resp.raise_for_status()
            rows.extend(resp.json())

        closed_rows = [r for r in rows if int(r[6]) < now_ms]
        forming_rows = [r for r in rows if int(r[6]) >= now_ms]
        df = pd.DataFrame([_kline_row_to_dict(r) for r in closed_rows])
        df = df.drop_duplicates("open_time").sort_values("open_time").tail(BAR_BUFFER_SIZE)
        self.bars[sym] = df.reset_index(drop=True)
        if forming_rows:
            self.partial_bars[sym] = _kline_row_to_dict(forming_rows[-1])
            self.binance_last_ms[sym] = now_ms
        if len(self.bars[sym]) < MIN_WARMUP_1M_BARS:
            raise RuntimeError(
                f"{sym} 初始 1m K 线不足: {len(self.bars[sym])} < {MIN_WARMUP_1M_BARS}"
            )

        # Three tiny 5m pages (~2,100 bars = 7.3d) for exact 7d vol baseline (vol_shock_1h_7d)
        step5 = 300_000
        p3_start = end_ms - 1000 * step5
        p2_start = p3_start - 1000 * step5
        p1_start = p2_start - 150 * step5
        rows_5m: list[list[Any]] = []
        for s5, e5 in ((p1_start, p2_start - 1), (p2_start, p3_start - 1), (p3_start, end_ms)):
            resp5 = await http.get(
                BINANCE_REST,
                params={
                    "symbol": binance_sym,
                    "interval": "5m",
                    "startTime": s5,
                    "endTime": e5,
                    "limit": 1000,
                },
            )
            resp5.raise_for_status()
            rows_5m.extend(resp5.json())
        buf5: dict[int, float] = {}
        for r5 in rows_5m:
            if int(r5[6]) < now_ms:
                end_ep = int(r5[0]) // 1000 + 300
                buf5[end_ep] = float(r5[4])
        self.bars_5m_close[sym] = {
            k: buf5[k] for k in sorted(buf5)[-BAR_5M_VOL_BUFFER:]
        }

        # Single lightweight REST call (120 bars) for Binance USD-M Perpetual 1m basis warmup
        try:
            resp_p = await http.get(
                BINANCE_FAPI_REST,
                params={
                    "symbol": binance_sym,
                    "interval": "1m",
                    "limit": PERP_BAR_BUFFER_SIZE,
                },
            )
            resp_p.raise_for_status()
            prows = resp_p.json()
            p_closed = [r for r in prows if int(r[6]) < now_ms]
            p_forming = [r for r in prows if int(r[6]) >= now_ms]
            pdf = pd.DataFrame([_kline_row_to_dict(r) for r in p_closed])
            pdf = (
                pdf.drop_duplicates("open_time")
                .sort_values("open_time")
                .tail(PERP_BAR_BUFFER_SIZE)
            )
            self.perp_bars[sym] = pdf.reset_index(drop=True)
            if p_forming:
                self.partial_perp_bars[sym] = _kline_row_to_dict(p_forming[-1])
                self.perp_last_ms[sym] = now_ms
        except Exception as exc:
            LOG.warning("%s %s Perp 1m 失败（将优雅降级为 0 基差）: %s", reason, sym, exc)
            self.perp_bars[sym] = pd.DataFrame()

        self._last_backfill_mono[sym] = time.monotonic()
        LOG.info(
            "已%s %s K线: 1m=%d 根 (%s ~ %s) | 5m_7d=%d 根 | perp_1m=%d 根",
            reason,
            sym,
            len(self.bars[sym]),
            self.bars[sym]["open_time"].iloc[0].strftime("%m-%d %H:%M"),
            self.bars[sym]["open_time"].iloc[-1].strftime("%m-%d %H:%M"),
            len(self.bars_5m_close[sym]),
            len(self.perp_bars[sym]),
        )

    async def bootstrap_klines(self, http: httpx.AsyncClient) -> None:
        """Fetch >= 1,750 closed 1m bars + 7-day 5m baseline so all v7 features are warm."""
        for sym in self.symbols:
            await self.bootstrap_symbol_klines(http, sym, reason="预热")

    async def refresh_recent_klines(self, http: httpx.AsyncClient, sym: str) -> None:
        """Top up latest 1m Spot & Perp bars and auto-heal >10m outages via full REST backfill."""
        binance_sym = SYMBOL_META[sym]["binance"]
        now_ms = int(time.time() * 1000)
        last_closed_ts = pd.to_datetime((now_ms // 60_000 - 1) * 60_000, unit="ms", utc=True)

        # If network outage created >8m gap or interior discontinuity, trigger full REST backfill
        now_mono = time.monotonic()
        cooldown_ok = (now_mono - self._last_backfill_mono.get(sym, 0.0)) >= 120.0
        spot_df = self.bars.get(sym)
        if cooldown_ok and _has_kline_gap(
            spot_df,
            expected_last_ts=last_closed_ts - pd.Timedelta(minutes=8),
            min_rows=MIN_WARMUP_1M_BARS,
        ):
            LOG.warning("检测到 %s Spot 1m K线断层或缺失，执行全量 REST 回补...", sym)
            await self.bootstrap_symbol_klines(http, sym, reason="断层回补")
            return

        resp = await http.get(
            BINANCE_REST,
            params={"symbol": binance_sym, "interval": "1m", "limit": 12},
        )
        resp.raise_for_status()
        rows = resp.json()
        closed = [_kline_row_to_dict(r) for r in rows if int(r[6]) < now_ms]
        forming = [_kline_row_to_dict(r) for r in rows if int(r[6]) >= now_ms]
        if closed:
            for cbar in closed:
                self._record_5m_close_from_1m(sym, cbar)
            df = pd.concat([self.bars[sym], pd.DataFrame(closed)], ignore_index=True)
            df = (
                df.drop_duplicates("open_time", keep="last")
                .sort_values("open_time")
                .tail(BAR_BUFFER_SIZE)
            )
            self.bars[sym] = df.reset_index(drop=True)
        if forming:
            self.partial_bars[sym] = forming[-1]
            self.binance_last_ms[sym] = now_ms

        # Re-verify continuity after incremental top-up (catches interior holes)
        if cooldown_ok and _has_kline_gap(
            self.bars.get(sym),
            expected_last_ts=last_closed_ts,
            min_rows=MIN_WARMUP_1M_BARS,
        ):
            LOG.warning("检测到 %s 增量刷新后仍存在 K线断层，执行全量 REST 回补...", sym)
            await self.bootstrap_symbol_klines(http, sym, reason="断层回补")
            return

        perp_df = self.perp_bars.get(sym)
        perp_gapped = _has_kline_gap(
            perp_df,
            expected_last_ts=last_closed_ts - pd.Timedelta(minutes=8),
            min_rows=min(60, PERP_BAR_BUFFER_SIZE),
        )
        if (
            perp_gapped
            or now_ms - self.perp_last_ms.get(sym, 0) > 2500
            or sym not in self.partial_perp_bars
        ):
            try:
                p_limit = PERP_BAR_BUFFER_SIZE if perp_gapped else 12
                resp_p = await http.get(
                    BINANCE_FAPI_REST,
                    params={"symbol": binance_sym, "interval": "1m", "limit": p_limit},
                )
                resp_p.raise_for_status()
                prows = resp_p.json()
                pclosed = [_kline_row_to_dict(r) for r in prows if int(r[6]) < now_ms]
                pforming = [_kline_row_to_dict(r) for r in prows if int(r[6]) >= now_ms]
                if pclosed:
                    prev_p = (
                        pd.DataFrame()
                        if perp_gapped
                        else self.perp_bars.get(sym, pd.DataFrame())
                    )
                    pdf = pd.concat([prev_p, pd.DataFrame(pclosed)], ignore_index=True)
                    pdf = (
                        pdf.drop_duplicates("open_time", keep="last")
                        .sort_values("open_time")
                        .tail(PERP_BAR_BUFFER_SIZE)
                    )
                    self.perp_bars[sym] = pdf.reset_index(drop=True)
                if pforming:
                    self.partial_perp_bars[sym] = pforming[-1]
                    self.perp_last_ms[sym] = now_ms
                if perp_gapped:
                    LOG.info("已回补 %s Perp 1m K线 (%d 根)", sym, len(self.perp_bars[sym]))
            except Exception as exc:
                LOG.debug("刷新 %s Perp 1m 失败: %s", sym, exc)

    def _signal_inplay_wakeup(self) -> None:
        if not self.enable_inplay_shadow:
            return
        now = time.time()
        secs_left = ((int(now) // 300) + 1) * 300 - now
        if 4.5 <= secs_left <= 61.0:
            self._inplay_wakeup.set()

    async def binance_ws_loop(self) -> None:
        k_streams = [SYMBOL_META[s]["stream"] for s in self.symbols]
        b_streams = [SYMBOL_META[s]["book_stream"] for s in self.symbols]
        streams = "/".join(k_streams + b_streams)
        url = f"{BINANCE_WS}?streams={streams}"
        kline_to_sym = {SYMBOL_META[s]["stream"]: s for s in self.symbols}
        book_to_sym = {SYMBOL_META[s]["book_stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Spot kline_1m+bookTicker WS 已连接 (%s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        now_ms = int(time.time() * 1000)

                        bsym = book_to_sym.get(stream_name)
                        if bsym is not None:
                            bid = float(data.get("b", 0.0))
                            ask = float(data.get("a", 0.0))
                            bid_qty = float(data.get("B", 0.0))
                            ask_qty = float(data.get("A", 0.0))
                            if bid > 0.0 and ask > 0.0:
                                self.spot_book_mid[bsym] = PricePoint(
                                    0.5 * (bid + ask), now_ms, now_ms
                                )
                                self.spot_ofi[bsym].update(bid, bid_qty, ask, ask_qty, now_ms)
                                self._signal_inplay_wakeup()
                            continue

                        sym = kline_to_sym.get(stream_name)
                        k = data.get("k") if isinstance(data, dict) else None
                        if not sym or not k:
                            continue
                        self.binance_last_ms[sym] = now_ms
                        bar = {
                            "open_time": pd.to_datetime(int(k["t"]), unit="ms", utc=True),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": pd.to_datetime(int(k["T"]), unit="ms", utc=True),
                            "quote_volume": float(k["q"]),
                            "trades": int(k["n"]),
                            "taker_buy_base": float(k["V"]),
                            "taker_buy_quote": float(k["Q"]),
                        }
                        if bool(k.get("x")):
                            self._record_5m_close_from_1m(sym, bar)
                            df = pd.concat([self.bars[sym], pd.DataFrame([bar])], ignore_index=True)
                            df = (
                                df.drop_duplicates("open_time", keep="last")
                                .sort_values("open_time")
                                .tail(BAR_BUFFER_SIZE)
                            )
                            self.bars[sym] = df.reset_index(drop=True)
                        else:
                            self.partial_bars[sym] = bar
                        self._signal_inplay_wakeup()
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Spot WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def binance_perp_kline_ws_loop(self) -> None:
        """Dedicated Binance USD-M Futures kline_1m WS (/market/stream, isolated from book)."""
        k_streams = [SYMBOL_META[s]["stream"] for s in self.symbols]
        streams = "/".join(k_streams)
        url = f"{BINANCE_FAPI_MARKET_WS}?streams={streams}"
        kline_to_sym = {SYMBOL_META[s]["stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Perp kline_1m 独立 WS 已连接 (/market/stream: %s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        sym = kline_to_sym.get(stream_name)
                        k = data.get("k") if isinstance(data, dict) else None
                        if not sym or not k:
                            continue
                        now_ms = int(time.time() * 1000)
                        self.perp_last_ms[sym] = now_ms
                        bar = {
                            "open_time": pd.to_datetime(int(k["t"]), unit="ms", utc=True),
                            "open": float(k["o"]),
                            "high": float(k["h"]),
                            "low": float(k["l"]),
                            "close": float(k["c"]),
                            "volume": float(k["v"]),
                            "close_time": pd.to_datetime(int(k["T"]), unit="ms", utc=True),
                            "quote_volume": float(k["q"]),
                            "trades": int(k["n"]),
                            "taker_buy_base": float(k["V"]),
                            "taker_buy_quote": float(k["Q"]),
                        }
                        if bool(k.get("x")):
                            prev_p = self.perp_bars.get(sym, pd.DataFrame())
                            pdf = pd.concat([prev_p, pd.DataFrame([bar])], ignore_index=True)
                            pdf = (
                                pdf.drop_duplicates("open_time", keep="last")
                                .sort_values("open_time")
                                .tail(PERP_BAR_BUFFER_SIZE)
                            )
                            self.perp_bars[sym] = pdf.reset_index(drop=True)
                        else:
                            self.partial_perp_bars[sym] = bar
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Perp kline_1m WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def binance_perp_book_ws_loop(self) -> None:
        """Dedicated Binance USD-M Futures bookTicker WS (/public/stream, isolated from klines)."""
        b_streams = [SYMBOL_META[s]["book_stream"] for s in self.symbols]
        streams = "/".join(b_streams)
        url = f"{BINANCE_FAPI_PUBLIC_WS}?streams={streams}"
        book_to_sym = {SYMBOL_META[s]["book_stream"]: s for s in self.symbols}
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    url, open_timeout=10, ping_interval=20, ping_timeout=15
                ) as ws:
                    LOG.info("Binance Perp bookTicker 独立 WS 已连接 (%s)", streams)
                    while not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except TimeoutError:
                            continue
                        msg = json.loads(raw)
                        stream_name = msg.get("stream", "")
                        data = msg.get("data", {})
                        bsym = book_to_sym.get(stream_name)
                        if bsym is None:
                            continue
                        bid = float(data.get("b", 0.0))
                        ask = float(data.get("a", 0.0))
                        bid_qty = float(data.get("B", 0.0))
                        ask_qty = float(data.get("A", 0.0))
                        if bid > 0.0 and ask > 0.0:
                            now_ms = int(time.time() * 1000)
                            ev_ms = int(data.get("E", now_ms))
                            self.perp_book_mid[bsym] = PricePoint(
                                0.5 * (bid + ask), ev_ms, now_ms
                            )
                            self.perp_ofi[bsym].update(bid, bid_qty, ask, ask_qty, now_ms)
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("Binance Perp bookTicker WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    async def rtds_ws_loop(self) -> None:
        subs = [
            {"topic": CHAINLINK_TOPIC, "type": "*"},
            {"topic": TWAP60_TOPIC, "type": "update"},
        ]
        sub_msg = json.dumps({"action": "subscribe", "subscriptions": subs})
        cl_to_sym = {SYMBOL_META[s]["chainlink"]: s for s in self.symbols}

        while not self._stop_event.is_set():
            try:
                async with websockets.connect(
                    RTDS_WS, open_timeout=10, ping_interval=None, max_queue=256
                ) as ws:
                    await ws.send(sub_msg)
                    LOG.info("Polymarket RTDS (Chainlink + TWAP60) WS 已连接")
                    last_ping = time.monotonic()
                    last_data = time.monotonic()
                    while not self._stop_event.is_set():
                        now_mono = time.monotonic()
                        if now_mono - last_data >= 25.0:
                            LOG.warning("RTDS WS 25s 无有效 Chainlink/TWAP60 推送，主动重连")
                            break
                        if now_mono - last_ping >= 10.0:
                            await ws.send("PING")
                            last_ping = now_mono
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except TimeoutError:
                            continue
                        if not isinstance(raw, str) or raw == "PONG":
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        topic = msg.get("topic")
                        payload = msg.get("payload")
                        if not isinstance(payload, dict):
                            continue
                        cl_sym = str(payload.get("symbol", "")).strip().lower()
                        sym = cl_to_sym.get(cl_sym)
                        if not sym:
                            continue
                        recv_ms = int(time.time() * 1000)
                        feed_ms = int(payload.get("timestamp", recv_ms))
                        feed_sec = int(round(feed_ms / 1000.0))
                        if topic == CHAINLINK_TOPIC:
                            val = float(payload.get("value", 0.0))
                            if math.isfinite(val) and val > 0.0:
                                self.chainlink_spot[sym] = PricePoint(val, feed_ms, recv_ms)
                                last_data = time.monotonic()
                                # Update Binance-Spot minus Chainlink-USD basis EMA (alpha=0.08)
                                sp_m = self.spot_book_mid.get(sym)
                                sp_px = (
                                    sp_m.value
                                    if sp_m is not None and (recv_ms - sp_m.recv_ms) <= 3000
                                    else (
                                        float(self.partial_bars[sym]["close"])
                                        if sym in self.partial_bars
                                        else None
                                    )
                                )
                                if sp_px is not None and sp_px > 0.0:
                                    raw_basis = sp_px - val
                                    prev_b = self.spot_cl_basis_ema.get(sym)
                                    self.spot_cl_basis_ema[sym] = (
                                        raw_basis
                                        if prev_b is None
                                        else (0.92 * prev_b + 0.08 * raw_basis)
                                    )
                                # Accumulate 1s Chainlink samples during the final-60s TWAP window
                                cur_ep = (feed_sec // 300) * 300
                                if cur_ep + 240 <= feed_sec < cur_ep + 300:
                                    self.cl_twap_1s.setdefault((sym, cur_ep), {})[feed_sec] = val
                                self._signal_inplay_wakeup()
                        elif topic == TWAP60_TOPIC and int(payload.get("window_s", 0)) == 60:
                            val = _parse_e18(str(payload.get("full_accuracy_value", "")))
                            if val is not None and math.isfinite(val) and val > 0.0:
                                self.chainlink_twap60[sym] = PricePoint(val, feed_ms, recv_ms)
                                last_data = time.monotonic()
                                # Lock exact 5m boundary open_ref from Chainlink TWAP60 (err <= 3s)
                                nearest_ep = int(round(feed_sec / 300.0)) * 300
                                err_s = abs(feed_sec - nearest_ep)
                                if err_s <= 3:
                                    ref_key = (sym, nearest_ep)
                                    if err_s <= self._cl_open_ref_err.get(ref_key, 999):
                                        self.cl_open_ref[ref_key] = (val, True)
                                        self._cl_open_ref_err[ref_key] = err_s
                                else:
                                    cur_ep = (feed_sec // 300) * 300
                                    if (sym, cur_ep) not in self.cl_open_ref:
                                        # Mid-window startup: mark unreliable so engine skips safely
                                        self.cl_open_ref[(sym, cur_ep)] = (val, False)
                                self._signal_inplay_wakeup()
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("RTDS WS 断开重连: %s", exc)
                    await asyncio.sleep(2.0)

    def _active_tokens(self) -> set[str]:
        """Subscribe CLOB WS to next_epoch (plus cur_epoch when inplay shadow is enabled)."""
        cur_epoch = (int(time.time()) // 300) * 300
        next_epoch = cur_epoch + 300
        epochs = (cur_epoch, next_epoch) if self.enable_inplay_shadow else (next_epoch,)
        tokens: set[str] = set()
        for ep in epochs:
            for sym in self.symbols:
                meta = self.markets.get((sym, ep))
                if meta is not None:
                    tokens.add(meta.up_token)
                    tokens.add(meta.down_token)
        return tokens

    async def clob_ws_loop(self) -> None:
        while not self._stop_event.is_set():
            tokens = sorted(self._active_tokens())
            if not tokens:
                await asyncio.sleep(1.0)
                continue
            self._subscribed_tokens = set(tokens)
            self.clob_tokens_changed.clear()
            sub = json.dumps({"type": "market", "assets_ids": tokens, "initial_dump": True})
            try:
                async with websockets.connect(
                    CLOB_WS, open_timeout=10, ping_interval=None, max_queue=512
                ) as ws:
                    await ws.send(sub)
                    LOG.info("Polymarket CLOB WS 已连接 (%d tokens)", len(tokens))
                    last_ping = time.monotonic()
                    while not self._stop_event.is_set():
                        if self.clob_tokens_changed.is_set():
                            break
                        if time.monotonic() - last_ping >= 10.0:
                            await ws.send("PING")
                            last_ping = time.monotonic()
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                        except TimeoutError:
                            continue
                        now_ms = int(time.time() * 1000)
                        self.clob_alive_ms = now_ms
                        if not isinstance(raw, str) or raw == "PONG":
                            continue
                        try:
                            payload = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        events = payload if isinstance(payload, list) else [payload]
                        book_updated = False
                        for ev in events:
                            if not isinstance(ev, dict):
                                continue
                            etype = ev.get("event_type")
                            if etype == "book":
                                aid = str(ev.get("asset_id", ""))
                                if aid:
                                    self.books.setdefault(aid, LiveBook()).apply_snapshot(
                                        ev.get("bids", []),
                                        ev.get("asks", []),
                                        now_ms,
                                    )
                                    book_updated = True
                            elif etype == "price_change":
                                for ch in ev.get("price_changes", []):
                                    aid = str(ch.get("asset_id", ""))
                                    if not aid or aid not in self.books:
                                        continue
                                    side = str(ch.get("side", ""))
                                    px = float(ch.get("price", 0.0))
                                    sz = float(ch.get("size", 0.0))
                                    if side and px > 0.0:
                                        self.books[aid].apply_delta(side, px, sz, now_ms)
                                        book_updated = True
                        if book_updated:
                            self._signal_inplay_wakeup()
            except (TimeoutError, ConnectionClosed, OSError, Exception) as exc:
                if not self._stop_event.is_set():
                    LOG.warning("CLOB WS 断开重连: %s", exc)
                    await asyncio.sleep(1.5)

    async def fetch_market_meta(
        self,
        http: httpx.AsyncClient,
        sym: str,
        epoch: int,
    ) -> MarketMeta | None:
        key = (sym, epoch)
        if key in self.markets:
            return self.markets[key]
        prefix = SYMBOL_META[sym]["slug_prefix"]
        slug = f"{prefix}-{epoch}"
        try:
            resp = await http.get(GAMMA_MARKET_URL.format(slug=slug))
            if resp.status_code != 200:
                return None
            d = resp.json()
        except Exception as exc:
            LOG.debug("读取市场 %s 失败: %s", slug, exc)
            return None

        if d.get("closed") is True or d.get("acceptingOrders") is False:
            return None
        try:
            outcomes = (
                json.loads(d["outcomes"]) if isinstance(d["outcomes"], str) else d["outcomes"]
            )
            token_ids = (
                json.loads(d["clobTokenIds"])
                if isinstance(d["clobTokenIds"], str)
                else d["clobTokenIds"]
            )
            if outcomes != ["Up", "Down"] or len(token_ids) != 2:
                return None
            fee_sched = d.get("feeSchedule") or {}
            fee_rate = float(fee_sched.get("rate", SYMBOL_META[sym]["default_fee"]))
            min_shares = float(d.get("orderMinSize") or 5.0)
            tick_size = float(d.get("orderPriceMinTickSize") or 0.01)
            meta = MarketMeta(
                symbol=sym,
                slug=slug,
                start_epoch=epoch,
                end_epoch=epoch + 300,
                condition_id=str(d["conditionId"]),
                up_token=str(token_ids[0]),
                down_token=str(token_ids[1]),
                fee_rate=fee_rate,
                min_shares=min_shares,
                tick_size=tick_size,
            )
        except Exception as exc:
            LOG.warning("解析市场元数据异常 %s: %s", slug, exc)
            return None

        self.markets[key] = meta
        new_tokens = self._active_tokens()
        if not new_tokens.issubset(self._subscribed_tokens):
            self.clob_tokens_changed.set()
        LOG.info(
            "发现市场 %s (fee=%.2f%%, min_shares=%.1f)",
            slug,
            fee_rate * 100.0,
            min_shares,
        )
        return meta

    async def market_discovery_loop(self, http: httpx.AsyncClient) -> None:
        while not self._stop_event.is_set():
            now = int(time.time())
            cur_epoch = (now // 300) * 300
            epochs = (
                (cur_epoch, cur_epoch + 300, cur_epoch + 600)
                if self.enable_inplay_shadow
                else (cur_epoch + 300, cur_epoch + 600)
            )
            for epoch in epochs:
                for sym in self.symbols:
                    if (sym, epoch) not in self.markets:
                        await self.fetch_market_meta(http, sym, epoch)
            active = self._active_tokens()
            if active and active != self._subscribed_tokens:
                self.clob_tokens_changed.set()
            # Prune very old metadata & in-play ring buffers from memory
            stale = [k for k, m in self.markets.items() if m.end_epoch < now - 900]
            for k in stale:
                old = self.markets.pop(k)
                self.books.pop(old.up_token, None)
                self.books.pop(old.down_token, None)
            cutoff_ep = cur_epoch - 900
            for k in [k for k in self.cl_open_ref if k[1] < cutoff_ep]:
                self.cl_open_ref.pop(k, None)
                self._cl_open_ref_err.pop(k, None)
            for k in [k for k in self.cl_twap_1s if k[1] < cutoff_ep]:
                self.cl_twap_1s.pop(k, None)
            for k in [k for k in self._inplay_bar_cache if k[1] < cutoff_ep]:
                self._inplay_bar_cache.pop(k, None)
            for k in [k for k in self._inplay_last_watch_mono if k[1] < cutoff_ep]:
                self._inplay_last_watch_mono.pop(k, None)
            await asyncio.sleep(5.0)

    async def _fetch_book_rest(self, http: httpx.AsyncClient, token_id: str) -> LiveBook | None:
        try:
            resp = await http.get(CLOB_BOOK_URL, params={"token_id": token_id})
            resp.raise_for_status()
            d = resp.json()
            book = LiveBook()
            book.apply_snapshot(d.get("bids", []), d.get("asks", []), int(time.time() * 1000))
            self.books[token_id] = book
            return book
        except Exception as exc:
            LOG.warning("REST 拉取订单簿失败 token=%s: %s", token_id[:12], exc)
            return None

    async def _get_fresh_books(
        self,
        http: httpx.AsyncClient,
        meta: MarketMeta,
        *,
        max_age_ms: int = 2500,
    ) -> tuple[LiveBook | None, LiveBook | None]:
        now_ms = int(time.time() * 1000)
        up = self.books.get(meta.up_token)
        dn = self.books.get(meta.down_token)
        need_up = (
            up is None or not up.asks or not up.bids or (now_ms - up.updated_ms) > max_age_ms
        )
        need_dn = (
            dn is None or not dn.asks or not dn.bids or (now_ms - dn.updated_ms) > max_age_ms
        )
        tasks = []
        if need_up:
            tasks.append(("up", self._fetch_book_rest(http, meta.up_token)))
        if need_dn:
            tasks.append(("dn", self._fetch_book_rest(http, meta.down_token)))
        if tasks:
            results = await asyncio.gather(*(t[1] for t in tasks))
            for (which, _), res in zip(tasks, results, strict=True):
                if which == "up" and res is not None:
                    up = res
                elif which == "dn" and res is not None:
                    dn = res
        return up, dn

    def _log_tag(self) -> str:
        return "PAPER"

    def _available_cash(self) -> float:
        return self.virtual_cash

    def _can_submit_new_order(self) -> tuple[bool, str | None]:
        return True, None

    def _btc_prior_for_epoch(self, target_epoch: int, now_ms: int) -> float | None:
        """Read fresh live BTC CLOB effective prior for ETH cross-asset opposition damping."""
        btc_meta = self.markets.get(("BTC", target_epoch))
        if btc_meta is None:
            return None
        btc_up = self.books.get(btc_meta.up_token)
        btc_dn = self.books.get(btc_meta.down_token)
        if btc_up is None or not btc_up.bids or not btc_up.asks:
            return None
        if (now_ms - btc_up.updated_ms) > 5000:
            return None
        prior, _ = _effective_prior_up(btc_up, btc_dn, min_notional=self.dust_min_notional)
        return prior

    async def _on_confirmed_decision(
        self,
        *,
        meta: MarketMeta,
        decision: PreOpenDecision,
        row: dict[str, Any],
        payload: dict[str, Any],
        scans: int,
    ) -> None:
        """Hook invoked after a decision is confirmed; overridden by live trader."""
        _ = (meta, decision, row, payload, scans)

    async def _on_settled_trade(
        self,
        *,
        item: dict[str, Any],
        up_won: bool,
        is_win: bool,
        pnl_usdc: float,
    ) -> float | None:
        """Hook invoked on settled trades; returning a float overrides recorded paper pnl."""
        _ = (item, up_won, is_win, pnl_usdc)
        return None

    def _extra_status_fields(self) -> dict[str, Any]:
        return {}

    def _notify_collateral_usdc(self) -> float | None:
        return None

    def _startup_telegram_text(self) -> str:
        dur = f"{self.duration_secs / 3600.0:.1f}h" if self.duration_secs > 0 else "24/7"
        return (
            f"🚀 [PreOpen {self._log_tag()} 启动]\n"
            f"时间：{fmt_bjt()} (+08:00)\n"
            f"标的：{','.join(self.symbols)} | 时长 {dur}\n"
            f"决策：PreOpen + 盘中Shadow(enabled={self.enable_inplay_shadow},"
            f"A={self.enable_inplay_module_a},B={self.enable_inplay_module_b}) | "
            f"跳过推送={self.telegram_include_skips}\n"
            f"结果：只读影子运行中"
        )

    def _extra_background_tasks(self, http: httpx.AsyncClient) -> list[asyncio.Task[Any]]:
        _ = http
        return []

    async def evaluate_window(
        self,
        http: httpx.AsyncClient,
        sym: str,
        target_epoch: int,
        *,
        finalize: bool = False,
    ) -> None:
        meta = self.markets.get((sym, target_epoch))
        if meta is None:
            meta = await self.fetch_market_meta(http, sym, target_epoch)
        if meta is None:
            if finalize:
                LOG.warning("跳过 %s-%d: 市场元数据缺失", sym, target_epoch)
            return
        if self.store.has_evaluated(meta.slug):
            return

        key = (sym, target_epoch)
        st = self._scan_state.setdefault(
            key,
            {
                "scans": 0,
                "streak_side": None,
                "streak_count": 0,
                "best_ev": None,
                "first_scan_secs": None,
            },
        )

        # Ensure Binance 1m buffer has no gap & partial bar for [T-60s, T) is ready
        expected_partial_ts = pd.to_datetime(target_epoch - 60, unit="s", utc=True)
        now_ms = int(time.time() * 1000)
        partial = self.partial_bars.get(sym)
        partial_ready = (
            partial is not None and pd.Timestamp(partial["open_time"]) == expected_partial_ts
        )
        spot_has_gap = _has_kline_gap(
            self.bars.get(sym),
            expected_last_ts=expected_partial_ts - pd.Timedelta(minutes=1),
            min_rows=MIN_WARMUP_1M_BARS,
        )
        if spot_has_gap or not partial_ready or now_ms - self.binance_last_ms.get(sym, 0) > 3500:
            if spot_has_gap or finalize or (float(target_epoch) - time.time()) <= 56.0:
                try:
                    await self.refresh_recent_klines(http, sym)
                except Exception as exc:
                    LOG.warning("刷新 %s Binance K线失败: %s", sym, exc)
                partial = self.partial_bars.get(sym)
                partial_ready = (
                    partial is not None
                    and pd.Timestamp(partial["open_time"]) == expected_partial_ts
                )
        if not partial_ready:
            if not finalize:
                # Wait briefly for the [T-60s, T) forming bar so minute % 5 == 4 stays aligned
                return
            partial = None

        # Use strict 2.5s book freshness on confirmation/final scans; 5s on routine scans
        book_age_limit = (
            2500 if (finalize or st["streak_count"] >= self.confirm_scans - 1) else 5000
        )
        up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=book_age_limit)
        secs_before_open = float(target_epoch) - time.time()
        if secs_before_open < self.min_secs_before_open and not finalize:
            return

        st["scans"] += 1
        if st["first_scan_secs"] is None:
            st["first_scan_secs"] = round(secs_before_open, 2)

        # Re-check Chainlink spot & TWAP60 freshness
        now_ms = int(time.time() * 1000)
        cl_spot = self.chainlink_spot.get(sym)
        cl_twap = self.chainlink_twap60.get(sym)
        cl_lag_secs = (
            max(0.0, (now_ms - cl_spot.recv_ms) / 1000.0) if cl_spot is not None else 999.0
        )
        twap_lag_secs = (
            max(0.0, (now_ms - cl_twap.recv_ms) / 1000.0) if cl_twap is not None else 999.0
        )

        # Use real Chainlink (live - twap60) when fresh; otherwise fall back to OHLC4 proxy
        if (
            cl_spot is not None
            and cl_twap is not None
            and cl_lag_secs <= 6.0
            and twap_lag_secs <= 6.0
        ):
            live_hs_diff: float | None = cl_spot.value - cl_twap.value
            hs_source = "chainlink_twap60"
        else:
            live_hs_diff = None
            hs_source = "binance_ohlc4_proxy"

        # If Chainlink WS is temporarily quiet, allow strategy to still evaluate using Binance proxy
        # while recording the exact true cl_lag_secs in the database for offline diagnostics.
        effective_cl_lag = cl_lag_secs if cl_lag_secs <= 6.0 else 0.0

        up_bid = up_book.best_bid() if up_book else None
        up_ask = up_book.best_ask() if up_book else None
        dn_bid = dn_book.best_bid() if dn_book else None
        dn_ask = dn_book.best_ask() if dn_book else None

        perp_partial = self.partial_perp_bars.get(sym)
        if (
            perp_partial is not None
            and pd.Timestamp(perp_partial["open_time"]) != expected_partial_ts
        ):
            perp_partial = None

        # Synchronized <2s Spot & Perp bookTicker mids eliminate kline push-interval skew
        sp_mid = self.spot_book_mid.get(sym)
        pp_mid = self.perp_book_mid.get(sym)
        live_perp_basis_bps: float | None = None
        perp_basis_source = "kline_close"
        if (
            sp_mid is not None
            and pp_mid is not None
            and (now_ms - sp_mid.recv_ms) <= 2000
            and (now_ms - pp_mid.recv_ms) <= 2000
            and sp_mid.value > 0.0
            and pp_mid.value > 0.0
        ):
            live_perp_basis_bps = 10000.0 * math.log(pp_mid.value / sp_mid.value)
            perp_basis_source = "book_ticker_sync"
        elif self.perp_bars.get(sym) is None or self.perp_bars[sym].empty:
            perp_basis_source = "unavailable_zero"

        feat_dict: dict[str, float] | None = None
        raw_tilt: float | None = None
        alpha_tilt: float | None = None
        feat_error: str | None = None
        macro_st = macro_event_status(target_epoch)
        elapsed_secs = max(1.0, min(60.0, 60.0 - secs_before_open))
        try:
            cur_px = (
                float(partial["close"])
                if partial is not None
                else float(self.bars[sym]["close"].iloc[-1])
            )
            vol_7d_5m = self._vol_7d_5m(sym, target_epoch, current_close=cur_px)
            feat_dict = latest_preopen_features(
                self.bars[sym],
                partial_bar=partial,
                partial_elapsed_secs=elapsed_secs if partial is not None else None,
                live_headstart_diff=live_hs_diff,
                vol_7d_5m=vol_7d_5m,
                raw_perp_1m=self.perp_bars.get(sym),
                partial_perp_bar=perp_partial,
                live_perp_basis_bps=live_perp_basis_bps,
            )
            raw_tilt = predict_tilt_dict(feat_dict, self.models[sym], apply_damping=False)
            alpha_tilt = predict_tilt_dict(
                feat_dict,
                self.models[sym],
                ts_sec=target_epoch,
                apply_damping=True,
            )
        except Exception as exc:
            feat_error = str(exc)

        strategy = self.strategies[sym]
        decision: PreOpenDecision | None = None
        skip_reason: str | None = None
        p_prior: float | None = None
        p_model: float | None = None
        p_lead: float | None = None
        prior_diag: dict[str, float] = {}
        clob_micro = _clob_microstructure_snapshot(up_book, dn_book)
        perp_ofi_snap = self.perp_ofi[sym].snapshot(now_ms)
        early_conf = _early_window_confidence(
            secs_before_open,
            trigger_secs=self.trigger_secs,
            early_cutoff_secs=self.early_confirm_cutoff_secs,
        )
        btc_prior_up: float | None = None
        btc_opposed = False
        opp_clob_imb: float | None = None
        opp_perp_imb: float | None = None

        if feat_error is not None or alpha_tilt is None:
            skip_reason = f"特征计算异常:{feat_error}"
        elif up_bid is None or up_ask is None or dn_bid is None or dn_ask is None:
            skip_reason = "盘口报价缺失"
        else:
            p_prior, prior_diag = _effective_prior_up(
                up_book, dn_book, min_notional=self.dust_min_notional
            )
            if p_prior is None:
                p_prior = 0.5 * (up_bid + up_ask)

            extra_mult = early_conf
            if sym == "ETH" and self.btc_opp_mult < 1.0:
                btc_prior_up = self._btc_prior_for_epoch(target_epoch, now_ms)
                if btc_prior_up is not None:
                    clipped_p = min(max(p_prior, 1e-4), 1.0 - 1e-4)
                    z_est = math.log(clipped_p / (1.0 - clipped_p)) + alpha_tilt
                    p_up_est = min(max(1.0 / (1.0 + math.exp(-z_est)), 0.001), 0.999)
                    ev_u_est = p_up_est - all_in_unit_cost(
                        up_ask, meta.fee_rate, strategy.execution_buffer
                    )
                    ev_d_est = (1.0 - p_up_est) - all_in_unit_cost(
                        dn_ask, meta.fee_rate, strategy.execution_buffer
                    )
                    side_sign = 1.0 if ev_u_est >= ev_d_est else -1.0
                    if side_sign * (btc_prior_up - 0.5) < -0.02:
                        btc_opposed = True
                        extra_mult *= self.btc_opp_mult

            snap = PreOpenOrderbookSnapshot(
                slug=meta.slug,
                secs_before_open=secs_before_open,
                up_bid=up_bid,
                up_ask=up_ask,
                down_bid=dn_bid,
                down_ask=dn_ask,
                up_depth=up_book.ask_levels() if up_book else (),
                down_depth=dn_book.ask_levels() if dn_book else (),
                fee_rate=meta.fee_rate,
                min_shares=meta.min_shares,
                available_cash=self._available_cash(),
                cl_lag_secs=effective_cl_lag,
                prior_up_override=p_prior,
            )
            before_skips = dict(strategy.skip_counts)
            vol_sh = float(feat_dict.get("vol_shock_1h_7d", 0.0)) if feat_dict else 0.0
            sh_15m = float(feat_dict.get("shock_15m_7d", 0.0)) if feat_dict else 0.0
            decision = strategy.evaluate_orderbook(
                snap,
                alpha_tilt=alpha_tilt,
                vol_shock_1h_7d=vol_sh,
                shock_15m_7d=sh_15m,
                extra_stake_mult=extra_mult,
            )
            if decision is None:
                # Identify exact skip reason recorded by strategy
                for k, v in strategy.skip_counts.items():
                    if v > before_skips.get(k, 0):
                        skip_reason = k
                        break
                skip_reason = skip_reason or "未触发信号"
            else:
                p_model = decision.p_model
                p_lead = decision.p_lead
                dual_blocked, opp_clob_imb, opp_perp_imb = _dual_l1_opposed(
                    decision.side, clob_micro, perp_ofi_snap
                )
                if dual_blocked:
                    decision = None
                    skip_reason = "双盘口强逆压过滤"

        if p_model is None and p_prior is not None and alpha_tilt is not None:
            # Record full model implied Up probability even on skipped rounds for offline replay
            clipped = min(max(p_prior, 1e-4), 1.0 - 1e-4)
            z_total = math.log(clipped / (1.0 - clipped)) + alpha_tilt
            p_model = float(1.0 / (1.0 + math.exp(-z_total)))
            p_lead = p_model

        if decision is not None:
            ev_now = decision.fill.expected_ev
            if st["best_ev"] is None or ev_now > st["best_ev"]:
                st["best_ev"] = round(ev_now, 4)
            if st["streak_side"] == decision.side:
                st["streak_count"] += 1
            else:
                st["streak_side"] = decision.side
                st["streak_count"] = 1

            in_early_window = secs_before_open > self.early_confirm_cutoff_secs
            allow_instant = (not in_early_window) and (ev_now >= self.instant_ev)
            confirmed = (
                st["streak_count"] >= self.confirm_scans
                or allow_instant
                or secs_before_open <= 5.0
                or finalize
            )
            if not confirmed:
                LOG.info(
                    "[%s WATCH] %s | t=-%.1fs side=%s ask=%.3f ev=%+.3f "
                    "stake=%.2fu(%.2fx) (待确认 %d/%d%s)",
                    self._log_tag(),
                    meta.slug,
                    secs_before_open,
                    decision.side,
                    decision.ask,
                    ev_now,
                    decision.fill.amount_usdc,
                    decision.stake_mult,
                    st["streak_count"],
                    self.confirm_scans,
                    " 早段禁免等" if in_early_window else "",
                )
                return

            can_submit, block_reason = self._can_submit_new_order()
            if not can_submit:
                decision = None
                skip_reason = block_reason or "风控暂停开仓"
                if not finalize:
                    return
        else:
            st["streak_side"] = None
            st["streak_count"] = 0
            if not finalize:
                # Keep monitoring the rest of [T-45s, T-1s] until a signal triggers or window ends
                return

        shadow_obs = strategy.last_shadow_obs
        micro_telemetry = {
            "spot": self.spot_ofi[sym].snapshot(now_ms),
            "perp": perp_ofi_snap,
            "clob": clob_micro,
            "prior_diag": prior_diag,
            "opp_clob_imb": opp_clob_imb,
            "opp_perp_imb": opp_perp_imb,
            "btc_prior_up": round(btc_prior_up, 5) if btc_prior_up is not None else None,
            "btc_opposed": btc_opposed,
            "early_conf": round(early_conf, 4),
        }
        stake_plan_dict = (
            {
                "target_usdc": decision.stake_plan.target_usdc,
                "multiplier": decision.stake_plan.multiplier,
                "expected_roi": decision.stake_plan.expected_roi,
                "roi_factor": decision.stake_plan.roi_factor,
                "payoff_factor": decision.stake_plan.payoff_factor,
                "shock_factor": decision.stake_plan.shock_factor,
                "extra_factor": decision.stake_plan.extra_factor,
            }
            if decision is not None and decision.stake_plan is not None
            else None
        )
        payload = {
            "symbol": sym,
            "slug": meta.slug,
            "strategy_variant": "v7.1-Clean",
            "model_version": self.models[sym].get("version"),
            "n_features": len(self.models[sym].get("features", ())),
            "condition_id": meta.condition_id,
            "min_shares": meta.min_shares,
            "tick_size": meta.tick_size,
            "sizing_mode": self.sizing_mode,
            "base_stake_usdc": self.stake_usdc,
            "stake_mult": decision.stake_mult if decision else None,
            "target_usdc": decision.target_usdc if decision else None,
            "stake_plan": stake_plan_dict,
            "scan_count": st["scans"],
            "streak_count": st["streak_count"],
            "first_scan_secs": st["first_scan_secs"],
            "best_ev_seen": st["best_ev"],
            "partial_elapsed_secs": round(elapsed_secs, 2),
            "up_bids_top5": (
                [[lv.price, lv.size] for lv in up_book.bid_levels(5)] if up_book else []
            ),
            "up_asks_top5": (
                [[lv.price, lv.size] for lv in up_book.ask_levels(5)] if up_book else []
            ),
            "down_bids_top5": (
                [[lv.price, lv.size] for lv in dn_book.bid_levels(5)] if dn_book else []
            ),
            "down_asks_top5": (
                [[lv.price, lv.size] for lv in dn_book.ask_levels(5)] if dn_book else []
            ),
            "partial_used": partial is not None,
            "perp_partial_used": perp_partial is not None,
            "perp_basis_source": perp_basis_source,
            "z_hs": round(feat_dict["z_hs"], 4) if feat_dict else None,
            "p_mm": round(feat_dict["p_mm"], 4) if feat_dict else None,
            "vol_shock_1h_7d": round(feat_dict["vol_shock_1h_7d"], 4) if feat_dict else None,
            "shock_15m_7d": round(feat_dict["shock_15m_7d"], 4) if feat_dict else None,
            "perp_basis_bps": round(feat_dict["perp_basis_bps"], 3) if feat_dict else None,
            "perp_basis_chg_1m_v": (
                round(feat_dict["perp_basis_chg_1m_v"], 4) if feat_dict else None
            ),
            "perp_basis_chg_5m_v": (
                round(feat_dict["perp_basis_chg_5m_v"], 4) if feat_dict else None
            ),
            "perp_basis_chg_15m_v": (
                round(feat_dict["perp_basis_chg_15m_v"], 4) if feat_dict else None
            ),
            "toh_x_ret5": round(feat_dict["toh_x_ret5"], 4) if feat_dict else None,
            "toh_x_crsi60": round(feat_dict["toh_x_crsi60"], 4) if feat_dict else None,
            "ntm_x_ret1": round(feat_dict["ntm_x_ret1"], 4) if feat_dict else None,
            "ntm_x_tbi1": round(feat_dict["ntm_x_tbi1"], 4) if feat_dict else None,
            "tbi_ret_div_5m": round(feat_dict["tbi_ret_div_5m"], 4) if feat_dict else None,
            "microstructure": micro_telemetry,
            "raw_tilt": round(raw_tilt, 5) if raw_tilt is not None else None,
            "macro_shock_active": macro_st.in_shock_window,
            "active_macro_event": macro_st.active_event,
            "shadow_obs": list(shadow_obs) if shadow_obs else None,
            "reason": decision.signal.reason if decision else skip_reason,
        }

        row = {
            "slug": meta.slug,
            "symbol": sym,
            "start_epoch": target_epoch,
            "end_epoch": meta.end_epoch,
            "evaluated_at": _utc_iso(),
            "secs_before_open": round(secs_before_open, 3),
            "fee_rate": meta.fee_rate,
            "up_bid": up_bid,
            "up_ask": up_ask,
            "down_bid": dn_bid,
            "down_ask": dn_ask,
            "p_prior": round(p_prior, 5) if p_prior is not None else None,
            "alpha_tilt": round(alpha_tilt, 5) if alpha_tilt is not None else None,
            "p_model": round(p_model, 5) if p_model is not None else None,
            "p_lead": round(p_lead, 5) if p_lead is not None else None,
            "cl_live": cl_spot.value if cl_spot else None,
            "cl_twap60": cl_twap.value if cl_twap else None,
            "cl_lag_secs": round(cl_lag_secs, 3) if cl_lag_secs < 900 else None,
            "headstart_source": hs_source,
            "action": "TRADE" if decision is not None else "SKIP",
            "side": decision.side if decision else None,
            "regime": decision.regime if decision else None,
            "ask_price": decision.ask if decision else None,
            "avg_fill_price": decision.fill.avg_price if decision else None,
            "limit_price": decision.fill.limit_price if decision else None,
            "shares": decision.fill.shares if decision else None,
            "stake_usdc": decision.fill.amount_usdc if decision else None,
            "expected_ev": decision.fill.expected_ev if decision else None,
            "skip_reason": None if decision else skip_reason,
            "payload_json": json.dumps(payload, ensure_ascii=False),
        }

        if decision is not None:
            await self._on_confirmed_decision(
                meta=meta,
                decision=decision,
                row=row,
                payload=payload,
                scans=st["scans"],
            )
            row["payload_json"] = json.dumps(payload, ensure_ascii=False)

        if self.store.record_window(row):
            _append_jsonl(self.decisions_path, {**row, "payload": payload})
            self.last_decisions[sym] = {
                "slug": meta.slug,
                "action": row["action"],
                "side": row["side"],
                "regime": row["regime"],
                "secs_before_open": row["secs_before_open"],
                "scan_count": st["scans"],
                "p_prior": row["p_prior"],
                "alpha_tilt": row["alpha_tilt"],
                "p_model": row["p_model"],
                "ask": row["ask_price"],
                "stake_usdc": row["stake_usdc"],
                "stake_mult": decision.stake_mult if decision else None,
                "expected_ev": row["expected_ev"],
                "skip_reason": row["skip_reason"],
                "headstart_source": hs_source,
            }
            if row["action"] == "TRADE" and decision is not None:
                LOG.info(
                    "[%s TRADE] %s | scan=#%d | %s",
                    self._log_tag(),
                    meta.slug,
                    st["scans"],
                    decision.signal.reason,
                )
                if self.notifier.enabled:
                    self.notifier.enqueue(
                        format_preopen_decision_msg(row=row, mode_tag=self._log_tag())
                    )
            else:
                LOG.info(
                    "[%s SKIP ] %s | scans=%d t=-%.2fs prior=%s tilt=%s reason=%s (%s)",
                    self._log_tag(),
                    meta.slug,
                    st["scans"],
                    secs_before_open,
                    f"{p_prior:.3f}" if p_prior is not None else "NA",
                    f"{alpha_tilt:+.3f}" if alpha_tilt is not None else "NA",
                    row["skip_reason"],
                    hs_source,
                )
                is_live_reject = str(row.get("skip_reason") or "").startswith("实盘未成交")
                if self.notifier.enabled and (self.telegram_include_skips or is_live_reject):
                    self.notifier.enqueue(
                        format_preopen_decision_msg(row=row, mode_tag=self._log_tag())
                    )
            self._scan_state.pop(key, None)

    async def decision_loop(self, http: httpx.AsyncClient) -> None:
        prefetched_epochs: set[int] = set()
        last_scan_mono: dict[tuple[str, int], float] = {}
        while not self._stop_event.is_set():
            now = time.time()
            if now >= self.deadline_at:
                if self.accepting_new:
                    self.accepting_new = False
                    LOG.info("已到达 24h 采集截止时间，停止新开仓，等待在途窗口结算...")
                await asyncio.sleep(1.0)
                continue

            next_epoch = ((int(now) // 300) + 1) * 300
            secs_left = next_epoch - now

            # Prune stale scan state from previous 5m windows
            stale_keys = [k for k in self._scan_state if k[1] < next_epoch]
            for k in stale_keys:
                self._scan_state.pop(k, None)
                last_scan_mono.pop(k, None)

            # Before trigger window: top up Binance 1m bars & ensure market metadata is ready
            prefetch_hi = self.trigger_secs + 12.0
            if self.trigger_secs < secs_left <= prefetch_hi and next_epoch not in prefetched_epochs:
                prefetched_epochs.add(next_epoch)
                for sym in self.symbols:
                    try:
                        await self.refresh_recent_klines(http, sym)
                        await self.fetch_market_meta(http, sym, next_epoch)
                    except Exception as exc:
                        LOG.warning("预热 %s-%d 失败: %s", sym, next_epoch, exc)

            # Continuous signal-triggered scan window: [min_secs_before_open, trigger_secs]
            if self.min_secs_before_open <= secs_left <= self.trigger_secs:
                finalize_cut = self.min_secs_before_open + 1.2
                finalize = secs_left <= finalize_cut
                cadence = (
                    0.45
                    if secs_left <= (self.min_secs_before_open + 3.0)
                    else self.scan_interval_secs
                )
                now_mono = time.monotonic()
                tasks = []
                for sym in self.symbols:
                    slug = f"{SYMBOL_META[sym]['slug_prefix']}-{next_epoch}"
                    if self.store.has_evaluated(slug):
                        continue
                    skey = (sym, next_epoch)
                    if finalize or (now_mono - last_scan_mono.get(skey, 0.0)) >= cadence:
                        last_scan_mono[skey] = now_mono
                        tasks.append(
                            self.evaluate_window(http, sym, next_epoch, finalize=finalize)
                        )
                if tasks:
                    await asyncio.gather(*tasks)

            sleep_s = 0.2 if secs_left <= (self.trigger_secs + 2.0) else 0.5
            await asyncio.sleep(sleep_s)

    def _build_inplay_arrays(
        self, sym: str, window_start_ts: int
    ) -> tuple[BarWindowArrays, PerpWindowArrays] | None:
        """Return cached O(1) 66-bar NumPy arrays ending at [T+180, T+240) for inplay scoring."""
        cache_key = (sym, window_start_ts)
        cached = self._inplay_bar_cache.get(cache_key)
        if cached is not None and cached[2]:
            return cached[0], cached[1]

        spot_df = self.bars.get(sym)
        if spot_df is None or len(spot_df) < 60:
            return None

        target_ts = pd.to_datetime(window_start_ts + 180, unit="s", utc=True)
        sub_s = spot_df.loc[spot_df["open_time"] <= target_ts].tail(66)
        spot_closed = True
        if sub_s.empty or pd.Timestamp(sub_s["open_time"].iloc[-1]) < target_ts:
            partial = self.partial_bars.get(sym)
            if partial is not None and pd.Timestamp(partial["open_time"]) == target_ts:
                sub_s = pd.concat([sub_s.tail(65), pd.DataFrame([partial])], ignore_index=True)
                spot_closed = False
            else:
                return None
        if len(sub_s) < 61 or pd.Timestamp(sub_s["open_time"].iloc[-1]) != target_ts:
            return None

        spot_arr = BarWindowArrays(
            open=sub_s["open"].to_numpy(dtype=np.float64, copy=True),
            high=sub_s["high"].to_numpy(dtype=np.float64, copy=True),
            low=sub_s["low"].to_numpy(dtype=np.float64, copy=True),
            close=sub_s["close"].to_numpy(dtype=np.float64, copy=True),
            quote_volume=sub_s["quote_volume"].to_numpy(dtype=np.float64, copy=True),
            taker_buy_quote=sub_s["taker_buy_quote"].to_numpy(dtype=np.float64, copy=True),
            trades=sub_s["trades"].to_numpy(dtype=np.float64, copy=True),
        )

        # Align Perp 1m bars to the exact same open_time index (graceful fallback if Perp absent)
        perp_df = self.perp_bars.get(sym)
        perp_closed = True
        perp_arr: PerpWindowArrays | None = None
        if perp_df is not None and len(perp_df) >= 55:
            sub_p = perp_df.loc[perp_df["open_time"] <= target_ts].tail(70)
            if sub_p.empty or pd.Timestamp(sub_p["open_time"].iloc[-1]) < target_ts:
                pp = self.partial_perp_bars.get(sym)
                if pp is not None and pd.Timestamp(pp["open_time"]) == target_ts:
                    sub_p = pd.concat([sub_p, pd.DataFrame([pp])], ignore_index=True)
                    perp_closed = False
            if not sub_p.empty:
                aligned_p = (
                    sub_p.drop_duplicates("open_time", keep="last")
                    .set_index("open_time")
                    .reindex(sub_s["open_time"])
                    .ffill()
                    .bfill()
                )
                if not aligned_p["close"].isna().any():
                    perp_arr = PerpWindowArrays(
                        close=aligned_p["close"].to_numpy(dtype=np.float64, copy=True),
                        quote_volume=aligned_p["quote_volume"].to_numpy(
                            dtype=np.float64, copy=True
                        ),
                        taker_buy_quote=aligned_p["taker_buy_quote"].to_numpy(
                            dtype=np.float64, copy=True
                        ),
                    )
        if perp_arr is None:
            perp_closed = False
            perp_arr = PerpWindowArrays(
                close=spot_arr.close.copy(),
                quote_volume=spot_arr.quote_volume.copy(),
                taker_buy_quote=spot_arr.taker_buy_quote.copy(),
            )

        self._inplay_bar_cache[cache_key] = (spot_arr, perp_arr, spot_closed and perp_closed)
        return spot_arr, perp_arr

    def _live_eff_price(self, sym: str, now_ms: int) -> tuple[float | None, float]:
        """Return basis-corrected live Chainlink-equivalent price and Chainlink lag in seconds."""
        cl = self.chainlink_spot.get(sym)
        cl_lag_secs = (
            max(0.05, min(5.0, (now_ms - cl.recv_ms) / 1000.0)) if cl is not None else 1.0
        )
        sp = self.spot_book_mid.get(sym)
        basis = self.spot_cl_basis_ema.get(sym)
        if sp is not None and (now_ms - sp.recv_ms) <= 2500 and basis is not None:
            eff = sp.value - basis
            if eff > 0.0 and math.isfinite(eff):
                return eff, cl_lag_secs
        if cl is not None and (now_ms - cl.recv_ms) <= 4000 and cl.value > 0.0:
            return cl.value, cl_lag_secs
        return None, cl_lag_secs

    async def inplay_shadow_loop(self, http: httpx.AsyncClient) -> None:
        """Event-driven read-only shadow loop for final-60s Module A (Salvage/Flip) & Module B."""
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._inplay_wakeup.wait(), timeout=0.5)
            except TimeoutError:
                pass
            self._inplay_wakeup.clear()

            if not self.accepting_new:
                continue

            now = time.time()
            cur_epoch = (int(now) // 300) * 300
            secs_left = float(cur_epoch + 300) - now
            if not (5.0 <= secs_left <= 60.0):
                continue

            now_mono = time.monotonic()
            now_ms = int(now * 1000)

            for sym in self.symbols:
                engine = self.inplay_engines.get(sym)
                if engine is None:
                    continue
                if (now_mono - self._inplay_last_eval_mono.get(sym, 0.0)) < 0.15:
                    continue
                self._inplay_last_eval_mono[sym] = now_mono

                slug = f"{SYMBOL_META[sym]['slug_prefix']}-{cur_epoch}"
                if engine.has_triggered(slug) or self.store.has_inplay_trade(slug):
                    continue

                meta = self.markets.get((sym, cur_epoch))
                if meta is None:
                    meta = await self.fetch_market_meta(http, sym, cur_epoch)
                if meta is None:
                    continue

                up_book = self.books.get(meta.up_token)
                dn_book = self.books.get(meta.down_token)
                if (
                    up_book is None
                    or dn_book is None
                    or (now_ms - up_book.updated_ms) > 4000
                    or (now_ms - dn_book.updated_ms) > 4000
                ):
                    up_book, dn_book = await self._get_fresh_books(http, meta, max_age_ms=3000)
                if up_book is None or dn_book is None:
                    continue

                open_ref, open_ref_reliable = self.cl_open_ref.get((sym, cur_epoch), (None, False))
                live_eff_px, cl_lag_secs = self._live_eff_price(sym, now_ms)
                if live_eff_px is None:
                    continue

                arrs = self._build_inplay_arrays(sym, cur_epoch)
                if arrs is None:
                    continue
                spot_arr, perp_arr = arrs

                cross_sym = "BTC" if sym == "ETH" else "ETH"
                cross_arrs = (
                    self._build_inplay_arrays(cross_sym, cur_epoch)
                    if cross_sym in self.bars
                    else None
                )
                if cross_arrs is not None:
                    cross_spot_arr, cross_perp_arr = cross_arrs
                    c_ref_pair = self.cl_open_ref.get((cross_sym, cur_epoch))
                    cross_open_ref = c_ref_pair[0] if (c_ref_pair and c_ref_pair[1]) else None
                    cross_live_eff_px, _ = self._live_eff_price(cross_sym, now_ms)
                else:
                    cross_spot_arr, cross_perp_arr = spot_arr, perp_arr
                    cross_open_ref = open_ref
                    cross_live_eff_px = live_eff_px

                twap_map = self.cl_twap_1s.get((sym, cur_epoch), {})
                known_twap_points = [v for _, v in sorted(twap_map.items())]
                preopen_pos = self.store.get_preopen_trade(slug)

                up_asks = [(lv.price, lv.size) for lv in up_book.ask_levels(12)]
                up_bids = [(lv.price, lv.size) for lv in up_book.bid_levels(12)]
                dn_asks = [(lv.price, lv.size) for lv in dn_book.ask_levels(12)]
                dn_bids = [(lv.price, lv.size) for lv in dn_book.bid_levels(12)]

                try:
                    decision = engine.evaluate(
                        slug=slug,
                        window_start_ts=cur_epoch,
                        secs_left=secs_left,
                        open_ref=open_ref,
                        open_ref_reliable=open_ref_reliable,
                        live_eff_px=live_eff_px,
                        known_twap_points=known_twap_points,
                        cl_lag_secs=cl_lag_secs,
                        spot=spot_arr,
                        perp=perp_arr,
                        cross_spot=cross_spot_arr,
                        cross_perp=cross_perp_arr,
                        up_asks=up_asks,
                        up_bids=up_bids,
                        down_asks=dn_asks,
                        down_bids=dn_bids,
                        fee_rate=meta.fee_rate,
                        min_shares=meta.min_shares,
                        tick_size=meta.tick_size,
                        available_cash=self._available_cash(),
                        preopen_pos=preopen_pos,
                        cross_open_ref=cross_open_ref,
                        cross_live_eff_px=cross_live_eff_px,
                    )
                except Exception as exc:
                    LOG.warning("[INPLAY ERR] %s 评估异常: %s", slug, exc)
                    continue

                if decision.total_compute_us > 0.0:
                    self._inplay_compute_samples_us.append(decision.total_compute_us)

                cl_age_ms = (
                    now_ms - self.chainlink_spot[sym].recv_ms
                    if sym in self.chainlink_spot
                    else None
                )
                perp_age_ms = (
                    now_ms - self.perp_last_ms[sym] if sym in self.perp_last_ms else None
                )
                clob_age_ms = max(now_ms - up_book.updated_ms, now_ms - dn_book.updated_ms)

                self.inplay_last_status[sym] = {
                    "slug": slug,
                    "secs_left": decision.secs_left,
                    "action": decision.action,
                    "lead_side": decision.lead_side,
                    "open_ref_reliable": open_ref_reliable,
                    "open_ref": decision.open_ref,
                    "live_eff_px": decision.live_eff_px,
                    "known_twap_secs": decision.known_twap_secs,
                    "z_v3": decision.z_v3,
                    "z_30m": decision.z_30m,
                    "p_cl_gauss": decision.p_cl_gauss,
                    "p_lgbm": decision.p_lgbm,
                    "p_final": decision.p_final,
                    "rev_ask": decision.rev_ask,
                    "hold_bid": decision.hold_bid,
                    "expected_ev": decision.expected_ev,
                    "skip_reason": decision.skip_reason,
                    "feature_us": decision.feature_us,
                    "lgbm_us": decision.lgbm_us,
                    "total_compute_us": decision.total_compute_us,
                    "clob_age_ms": clob_age_ms,
                    "perp_age_ms": perp_age_ms,
                    "chainlink_age_ms": cl_age_ms,
                    "has_preopen_pos": preopen_pos is not None,
                    "updated_at": _utc_iso(now),
                }

                if decision.action in ("MODULE_A", "MODULE_B"):
                    engine.mark_triggered(slug)
                    salv = decision.salvage
                    snipe = decision.snipe_fill
                    snipe_unit = (
                        round(all_in_unit_cost(snipe.avg_price, meta.fee_rate), 5)
                        if snipe is not None
                        else None
                    )
                    payload = {
                        "open_ref": decision.open_ref,
                        "live_eff_px": decision.live_eff_px,
                        "reference_px": decision.reference_px,
                        "known_twap_secs": decision.known_twap_secs,
                        "spot_cl_basis_ema": round(self.spot_cl_basis_ema.get(sym, 0.0), 4),
                        "preopen_pos": (
                            {
                                "side": preopen_pos.side,
                                "shares": preopen_pos.shares,
                                "stake_usdc": preopen_pos.stake_usdc,
                                "avg_price": preopen_pos.avg_price,
                            }
                            if preopen_pos is not None
                            else None
                        ),
                        "salvage_expected_gain": (
                            salv.expected_gain_vs_hold if salv is not None else None
                        ),
                        "snipe_limit_price": snipe.limit_price if snipe is not None else None,
                    }
                    row = {
                        "slug": slug,
                        "symbol": sym,
                        "start_epoch": cur_epoch,
                        "end_epoch": meta.end_epoch,
                        "triggered_at": _utc_iso(now),
                        "secs_left": decision.secs_left,
                        "module": decision.action,
                        "lead_side": decision.lead_side,
                        "z_v3": decision.z_v3,
                        "z_30m": decision.z_30m,
                        "p_cl_gauss": decision.p_cl_gauss,
                        "p_lgbm": decision.p_lgbm,
                        "p_final": decision.p_final,
                        "rev_ask": decision.rev_ask,
                        "hold_bid": decision.hold_bid,
                        "expected_ev": decision.expected_ev,
                        "salvage_side": salv.side if salv is not None else None,
                        "salvage_shares": salv.shares if salv is not None else None,
                        "salvage_avg_bid": salv.avg_bid if salv is not None else None,
                        "salvage_net_proceeds": (
                            salv.net_proceeds_usdc if salv is not None else None
                        ),
                        "snipe_side": decision.lead_side if snipe is not None else None,
                        "snipe_shares": snipe.shares if snipe is not None else None,
                        "snipe_stake_usdc": snipe.amount_usdc if snipe is not None else None,
                        "snipe_avg_price": snipe.avg_price if snipe is not None else None,
                        "snipe_unit_cost": snipe_unit,
                        "fee_rate": meta.fee_rate,
                        "feature_us": decision.feature_us,
                        "lgbm_us": decision.lgbm_us,
                        "total_compute_us": decision.total_compute_us,
                        "clob_age_ms": clob_age_ms,
                        "perp_age_ms": perp_age_ms,
                        "chainlink_age_ms": cl_age_ms,
                        "payload_json": json.dumps(payload, ensure_ascii=False),
                    }
                    if self.store.record_inplay_trade(row):
                        _append_jsonl(
                            self.decisions_path,
                            {"record_type": "inplay_shadow", **row, "payload": payload},
                        )
                        tag = "INPLAY-A" if decision.action == "MODULE_A" else "INPLAY-B"
                        salv_txt = (
                            f"salvage={salv.side} {salv.shares:.1f}sh@{salv.avg_bid:.3f}"
                            f"(+{salv.net_proceeds_usdc:.2f}u)"
                            if salv is not None
                            else "salvage=NONE"
                        )
                        snipe_txt = (
                            f"snipe={decision.lead_side} {snipe.shares:.1f}sh@{snipe.avg_price:.3f}"
                            f"({snipe.amount_usdc:.2f}u, ev={decision.expected_ev:+.3f})"
                            if snipe is not None
                            else "snipe=NONE"
                        )
                        LOG.info(
                            "[%s SHADOW] %s | t=%.1fs z_v3=%.2f p_cl=%.3f p_lgb=%.3f "
                            "p_fin=%.3f | %s | %s | comp=%.0fus perp=%sms clob=%sms cl=%sms",
                            tag,
                            slug,
                            decision.secs_left,
                            decision.z_v3,
                            decision.p_cl_gauss,
                            decision.p_lgbm,
                            decision.p_final,
                            salv_txt,
                            snipe_txt,
                            decision.total_compute_us,
                            perp_age_ms,
                            clob_age_ms,
                            cl_age_ms,
                        )
                        if self.notifier.enabled:
                            self.notifier.enqueue(format_inplay_trigger_msg(row=row))
                else:
                    wkey = (sym, cur_epoch)
                    if (now_mono - self._inplay_last_watch_mono.get(wkey, 0.0)) >= 12.0:
                        self._inplay_last_watch_mono[wkey] = now_mono
                        LOG.info(
                            "[INPLAY WATCH] %s | t=%.1fs ref_ok=%s twap_s=%d z_v3=%.2f "
                            "p_cl=%.3f p_lgb=%.3f p_fin=%.3f ask=%s | %s | comp=%.0fus perp=%sms",
                            slug,
                            decision.secs_left,
                            open_ref_reliable,
                            decision.known_twap_secs,
                            decision.z_v3,
                            decision.p_cl_gauss,
                            decision.p_lgbm,
                            decision.p_final,
                            f"{decision.rev_ask:.3f}" if decision.rev_ask is not None else "NA",
                            decision.skip_reason,
                            decision.total_compute_us,
                            perp_age_ms,
                        )

    async def _fetch_slug_resolution(
        self, http: httpx.AsyncClient, slug: str
    ) -> bool | None:
        try:
            resp = await http.get(GAMMA_MARKET_URL.format(slug=slug))
            if resp.status_code != 200:
                return None
            d = resp.json()
            if d.get("closed") is not True:
                return None
            raw_prices = d.get("outcomePrices")
            prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
            if not isinstance(prices, list) or len(prices) != 2:
                return None
            p_up_final = float(prices[0])
            p_dn_final = float(prices[1])
            if max(p_up_final, p_dn_final) < 0.99:
                return None
            return p_up_final > p_dn_final
        except Exception as exc:
            LOG.debug("轮询结算 %s 失败: %s", slug, exc)
            return None

    async def settlement_loop(self, http: httpx.AsyncClient) -> None:
        while not self._stop_event.is_set():
            try:
                now_epoch = int(time.time())
                resolved_cache: dict[str, bool] = {}
                pending = self.store.unsettled_windows(now_epoch)
                for item in pending:
                    slug = item["slug"]
                    up_won = await self._fetch_slug_resolution(http, slug)
                    if up_won is None:
                        continue
                    resolved_cache[slug] = up_won
                    won: int | None = None
                    pnl_usdc: float | None = None
                    sym = item["symbol"]
                    strat = self.strategies[sym]

                    if item["action"] == "TRADE":
                        side = item["side"]
                        is_win = (side == "YES" and up_won) or (side == "NO" and not up_won)
                        won = int(is_win)
                        shares = float(item["shares"] or 0.0)
                        avg_px = float(item["avg_fill_price"] or item["ask_price"] or 0.5)
                        fee_rate = float(item["fee_rate"])
                        unit_cost = all_in_unit_cost(avg_px, fee_rate)
                        cost_total = shares * unit_cost
                        pnl_usdc = round((shares * 1.0 - cost_total) if is_win else -cost_total, 4)
                        override_pnl = await self._on_settled_trade(
                            item=item,
                            up_won=up_won,
                            is_win=is_win,
                            pnl_usdc=pnl_usdc,
                        )
                        if override_pnl is not None:
                            pnl_usdc = round(float(override_pnl), 4)
                        strat.tracker.record(
                            float(item["ask_price"]),
                            is_win,
                            p_model=(
                                float(item["p_model"]) if item["p_model"] is not None else None
                            ),
                            round_id=slug,
                        )
                        LOG.info(
                            "[SETTLE TRADE] %s | up_won=%s side=%s -> %s | pnl=%+.3fu",
                            slug,
                            up_won,
                            side,
                            "WIN" if is_win else "LOSS",
                            pnl_usdc,
                        )
                    else:
                        # Shadow recovery update if Bayesian tracker is enabled
                        try:
                            payload = json.loads(item["payload_json"])
                            sh = payload.get("shadow_obs")
                            if sh and len(sh) == 4:
                                strat.record_shadow_outcome(
                                    str(sh[0]),
                                    sh[1],
                                    float(sh[2]),
                                    float(sh[3]),
                                    up_won=up_won,
                                )
                        except Exception:
                            pass
                        LOG.debug("[SETTLE SKIP ] %s | up_won=%s", slug, up_won)

                    self.store.settle_window(slug, up_won=up_won, won=won, pnl_usdc=pnl_usdc)
                    if item["action"] == "TRADE" and self.notifier.enabled and pnl_usdc is not None:
                        st_sym = (self.store.summary().get("by_symbol") or {}).get(sym) or {}
                        t_settled = int(st_sym.get("trades_settled") or 0)
                        w_cnt = int(round(float(st_sym.get("win_rate") or 0.0) * t_settled))
                        self.notifier.enqueue(
                            format_preopen_settlement_msg(
                                item=item,
                                up_won=up_won,
                                is_win=bool(won),
                                pnl_usdc=pnl_usdc,
                                mode_tag=self._log_tag(),
                                cum_pnl_usdc=float(st_sym.get("total_pnl_usdc") or pnl_usdc),
                                cum_wins=w_cnt,
                                cum_losses=max(0, t_settled - w_cnt),
                                collateral_usdc=self._notify_collateral_usdc(),
                            )
                        )

                # Settle any triggered in-play shadow trades (Module A / Module B)
                pending_ip = self.store.unsettled_inplay_trades(now_epoch)
                for ip in pending_ip:
                    slug = ip["slug"]
                    up_won = resolved_cache.get(slug)
                    if up_won is None:
                        up_won = await self._fetch_slug_resolution(http, slug)
                    if up_won is None:
                        continue

                    salvage_delta = 0.0
                    if ip["salvage_side"] and ip["salvage_shares"]:
                        old_won = (ip["salvage_side"] == "YES" and up_won) or (
                            ip["salvage_side"] == "NO" and not up_won
                        )
                        hold_payout = float(ip["salvage_shares"]) if old_won else 0.0
                        salvage_delta = float(ip["salvage_net_proceeds"] or 0.0) - hold_payout

                    snipe_won: int | None = None
                    snipe_pnl = 0.0
                    if ip["snipe_side"] and ip["snipe_shares"]:
                        s_won = (ip["snipe_side"] == "YES" and up_won) or (
                            ip["snipe_side"] == "NO" and not up_won
                        )
                        snipe_won = int(s_won)
                        s_shares = float(ip["snipe_shares"])
                        s_avg = float(ip["snipe_avg_price"] or 0.5)
                        s_unit = all_in_unit_cost(s_avg, float(ip["fee_rate"] or 0.01))
                        s_cost = s_shares * s_unit
                        snipe_pnl = (s_shares - s_cost) if s_won else -s_cost

                    self.store.settle_inplay_trade(
                        slug,
                        up_won=up_won,
                        snipe_won=snipe_won,
                        salvage_delta_pnl=salvage_delta,
                        snipe_pnl=snipe_pnl,
                    )
                    LOG.info(
                        "[SETTLE %s] %s | up_won=%s snipe=%s(%s) | "
                        "salv_delta=%+.3fu snipe_pnl=%+.3fu total=%+.3fu",
                        ip["module"],
                        slug,
                        up_won,
                        ip["snipe_side"] or "NONE",
                        "WIN" if snipe_won == 1 else ("LOSS" if snipe_won == 0 else "NA"),
                        salvage_delta,
                        snipe_pnl,
                        salvage_delta + snipe_pnl,
                    )
                    if self.notifier.enabled:
                        self.notifier.enqueue(
                            format_inplay_settlement_msg(
                                ip=ip,
                                up_won=up_won,
                                snipe_won=snipe_won,
                                salvage_delta=salvage_delta,
                                snipe_pnl=snipe_pnl,
                            )
                        )

                # If past deadline and all pending settled (or waited > 7m past deadline), exit!
                if not self.accepting_new:
                    remaining = self.store.unsettled_windows(now_epoch + 3600)
                    remaining_ip = self.store.unsettled_inplay_trades(now_epoch + 3600)
                    if (not remaining and not remaining_ip) or time.time() >= (
                        self.deadline_at + 420.0
                    ):
                        LOG.info("所有在途窗口已结算（或超过 7 分钟等待上限），模拟测试完成。")
                        self._stop_event.set()
                        break
            except Exception:
                LOG.exception("结算循环发生未预期异常，15秒后继续重试")

            await asyncio.sleep(15.0)

    def _models_summary(self) -> dict[str, Any]:
        return {
            sym: {
                "version": m.get("version"),
                "n_features": len(m.get("features", ())),
                "perp_enabled": m.get("perp_enabled"),
                "train_start": m.get("train_start"),
                "train_end": m.get("train_end"),
                "train_days": m.get("train_days"),
                "half_life_days": m.get("half_life_days"),
                "train_rows": m.get("train_rows"),
                "n_eff": m.get("n_eff"),
                "l2": m.get("l2"),
                "cont_alpha": m.get("cont_alpha"),
                "vol_shock_tau": m.get("vol_shock_tau"),
                "vol_shock_gamma": m.get("vol_shock_gamma"),
                "jump_15m_tau": m.get("jump_15m_tau"),
                "jump_15m_gamma": m.get("jump_15m_gamma"),
                "macro_shock_mult": m.get("macro_shock_mult"),
            }
            for sym, m in self.models.items()
        }

    async def status_loop(self) -> None:
        while not self._stop_event.is_set():
            now = time.time()
            now_ms = int(now * 1000)
            cur_epoch = (int(now) // 300) * 300
            feeds: dict[str, Any] = {
                "clob_age_ms": (now_ms - self.clob_alive_ms) if self.clob_alive_ms else None,
                "books_cached": len(self.books),
            }
            for sym in self.symbols:
                b_ms = self.binance_last_ms.get(sym, 0)
                p_ms = self.perp_last_ms.get(sym, 0)
                sp_m = self.spot_book_mid.get(sym)
                pp_m = self.perp_book_mid.get(sym)
                live_bps = (
                    round(10000.0 * math.log(pp_m.value / sp_m.value), 3)
                    if sp_m and pp_m and sp_m.value > 0.0 and pp_m.value > 0.0
                    else None
                )
                cl = self.chainlink_spot.get(sym)
                tw = self.chainlink_twap60.get(sym)
                sp_ofi = self.spot_ofi[sym].snapshot(now_ms)
                pp_ofi = self.perp_ofi[sym].snapshot(now_ms)
                ref_pair = self.cl_open_ref.get((sym, cur_epoch))
                feeds[sym] = {
                    "bars_1m": len(self.bars.get(sym, ())),
                    "bars_5m_7d": len(self.bars_5m_close.get(sym, ())),
                    "perp_bars_1m": len(self.perp_bars.get(sym, ())),
                    "binance_age_ms": (now_ms - b_ms) if b_ms else None,
                    "perp_age_ms": (now_ms - p_ms) if p_ms else None,
                    "spot_book_age_ms": (now_ms - sp_m.recv_ms) if sp_m else None,
                    "perp_book_age_ms": (now_ms - pp_m.recv_ms) if pp_m else None,
                    "live_perp_basis_bps": live_bps,
                    "spot_ofi_10s": sp_ofi["ofi_10s_norm"] if sp_ofi else None,
                    "spot_micro_dev_bps": sp_ofi["micro_dev_bps"] if sp_ofi else None,
                    "perp_ofi_10s": pp_ofi["ofi_10s_norm"] if pp_ofi else None,
                    "perp_micro_dev_bps": pp_ofi["micro_dev_bps"] if pp_ofi else None,
                    "chainlink_age_ms": (now_ms - cl.recv_ms) if cl else None,
                    "twap60_age_ms": (now_ms - tw.recv_ms) if tw else None,
                    "chainlink_px": round(cl.value, 4) if cl else None,
                    "twap60_px": round(tw.value, 4) if tw else None,
                    "spot_cl_basis_ema": (
                        round(self.spot_cl_basis_ema[sym], 4)
                        if sym in self.spot_cl_basis_ema
                        else None
                    ),
                    "open_ref": round(ref_pair[0], 4) if ref_pair is not None else None,
                    "open_ref_reliable": bool(ref_pair[1]) if ref_pair is not None else False,
                }
            models_meta = self._models_summary()
            first_model = next(iter(models_meta.values()), {})
            mcal = macro_event_status(int(now))
            comp_samples = list(self._inplay_compute_samples_us)
            inplay_telemetry = {
                "enabled": self.enable_inplay_shadow,
                "module_a_enabled": self.enable_inplay_module_a,
                "module_b_enabled": self.enable_inplay_module_b,
                "snipe_stake_usdc": self.inplay_snipe_usdc,
                "eval_samples": len(comp_samples),
                "p50_compute_us": (
                    round(float(np.percentile(comp_samples, 50)), 1) if comp_samples else None
                ),
                "p95_compute_us": (
                    round(float(np.percentile(comp_samples, 95)), 1) if comp_samples else None
                ),
                "last_status": self.inplay_last_status,
            }
            status = {
                "mode": "paper_readonly",
                "strategy": "preopen-alpha-5m",
                "strategy_variant": "v7.1-Clean",
                "model_version": first_model.get("version"),
                "n_features": first_model.get("n_features"),
                "sizing_mode": self.sizing_mode,
                "base_stake_usdc": self.stake_usdc,
                "min_stake_mult": self.min_stake_mult,
                "max_stake_mult": self.max_stake_mult,
                "max_order_usdc": self.max_order_usdc,
                "max_vol_shock": self.max_vol_shock,
                "min_ask": self.min_ask,
                "max_ask": self.max_ask,
                "trigger_secs": self.trigger_secs,
                "early_confirm_cutoff_secs": self.early_confirm_cutoff_secs,
                "min_secs_before_open": self.min_secs_before_open,
                "scan_interval_secs": self.scan_interval_secs,
                "confirm_scans": self.confirm_scans,
                "instant_ev": self.instant_ev,
                "allow_contrarian": self.allow_contrarian,
                "models": models_meta,
                "macro_calendar": {
                    "in_shock_window": mcal.in_shock_window,
                    "macro_mult": mcal.macro_mult,
                    "active_event": mcal.active_event,
                    "next_event": mcal.next_event,
                    "hours_to_next": (
                        round(mcal.mins_to_next / 60.0, 2)
                        if mcal.mins_to_next is not None
                        else None
                    ),
                },
                "pid": os.getpid(),
                "ts": int(now),
                "updated_at": _utc_iso(now),
                "started_at": _utc_iso(self.started_at),
                "elapsed_hours": round((now - self.started_at) / 3600.0, 3),
                "remaining_hours": (
                    round(max(0.0, self.deadline_at - now) / 3600.0, 3)
                    if math.isfinite(self.deadline_at)
                    else None
                ),
                "accepting_new": self.accepting_new,
                "symbols": self.symbols,
                "feeds": feeds,
                "last_decisions": self.last_decisions,
                "inplay_shadow": inplay_telemetry,
                "telegram": {
                    "enabled": self.notifier.enabled,
                    "include_skips": self.telegram_include_skips,
                    "sent": self.notifier.sent_count,
                    "failed": self.notifier.failed_count,
                    "dropped": self.notifier.dropped_count,
                },
                "summary": self.store.summary(),
            }
            status.update(self._extra_status_fields())
            _atomic_write_json(self.status_path, status)
            await asyncio.sleep(10.0)

    @staticmethod
    def _log_task_crash(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            LOG.error("后台任务 %s 异常退出: %r", task.get_name(), exc, exc_info=exc)

    async def run(self) -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self._stop_event.set)
            except NotImplementedError:
                pass

        headers = {"User-Agent": "preopen-alpha-paper/1.0"}
        async with httpx.AsyncClient(timeout=8.0, headers=headers) as http:
            await self.bootstrap_klines(http)
            tasks = [
                asyncio.create_task(self.binance_ws_loop(), name="binance_ws"),
                asyncio.create_task(
                    self.binance_perp_kline_ws_loop(), name="binance_perp_kline_ws"
                ),
                asyncio.create_task(
                    self.binance_perp_book_ws_loop(), name="binance_perp_book_ws"
                ),
                asyncio.create_task(self.rtds_ws_loop(), name="rtds_ws"),
                asyncio.create_task(self.market_discovery_loop(http), name="market_discovery"),
                asyncio.create_task(self.clob_ws_loop(), name="clob_ws"),
                asyncio.create_task(self.decision_loop(http), name="decision"),
                asyncio.create_task(self.settlement_loop(http), name="settlement"),
                asyncio.create_task(self.status_loop(), name="status"),
            ]
            if self.enable_inplay_shadow:
                tasks.append(
                    asyncio.create_task(self.inplay_shadow_loop(http), name="inplay_shadow")
                )
            if self.notifier.enabled:
                tasks.append(
                    asyncio.create_task(
                        self.notifier.worker_loop(http, self._stop_event),
                        name="telegram_notifier",
                    )
                )
                self.notifier.enqueue(self._startup_telegram_text())
            tasks.extend(self._extra_background_tasks(http))
            for task in tasks:
                task.add_done_callback(self._log_task_crash)
            await self._stop_event.wait()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

            summary = self.store.summary()
            if self.notifier.enabled:
                ip = summary.get("inplay_shadow") or {}
                ma = ip.get("module_a") or {}
                mb = ip.get("module_b") or {}
                po_pnl = sum(
                    float(st.get("total_pnl_usdc") or 0.0)
                    for st in (summary.get("by_symbol") or {}).values()
                )
                po_tr = sum(
                    int(st.get("trades_settled") or 0)
                    for st in (summary.get("by_symbol") or {}).values()
                )
                ma_pnl = float(ma.get("total_pnl") or 0.0)
                mb_pnl = float(mb.get("total_pnl") or 0.0)
                await self.notifier.send_once(
                    http,
                    f"🏁 [PreOpen {self._log_tag()} 模拟结束]\n"
                    f"时间：{fmt_bjt()} (+08:00)\n"
                    f"标的：{','.join(self.symbols)}\n"
                    f"决策：累计评估 {summary.get('total_windows', 0)} 窗 | "
                    f"PreOpen={po_tr}笔 | 模块A={ma.get('triggered', 0)}笔 | "
                    f"模块B={mb.get('triggered', 0)}笔\n"
                    f"结果：PreOpen {po_pnl:+.2f}u | 模块A {ma_pnl:+.2f}u | "
                    f"模块B {mb_pnl:+.2f}u",
                )

        report = {
            "finished_at": _utc_iso(),
            "started_at": _utc_iso(self.started_at),
            "elapsed_hours": round((time.time() - self.started_at) / 3600.0, 3),
            "summary": summary,
        }
        _atomic_write_json(self.data_dir / "summary_report.json", report)
        self.store.close()
        return report


def print_report(data_dir: Path) -> None:
    db_path = data_dir / "paper.sqlite3"
    if not db_path.exists():
        print(f"未找到模拟盘数据库: {db_path}")
        return
    store = PaperStore(db_path)
    summary = store.summary()
    store.close()

    print(f"=== preopen-alpha-5m 模拟盘报告 ({db_path}) ===")
    print(f"总评估窗口数: {summary['total_windows']}")
    for sym, st in summary["by_symbol"].items():
        print(
            f"\n[{sym}] 窗口={st['windows_evaluated']} (已结算={st['windows_settled']}) | "
            f"交易={st['trades_total']} (已结算={st['trades_settled']}, "
            f"覆盖率={st['coverage'] * 100:.1f}%)"
        )
        print(
            f"  胜率={st['win_rate'] * 100:.2f}% vs 平均全成本={st['avg_unit_cost'] * 100:.2f}% | "
            f"ROI={st['roi'] * 100:+.2f}% | PnL={st['total_pnl_usdc']:+.3f}u | "
            f"DD={st['max_drawdown_usdc']:.3f}u | z={st['z_vs_cost']:+.2f}"
        )
        if st.get("avg_stake_usdc") is not None:
            print(
                f"  动态下注: 均值={st['avg_stake_usdc']:.2f}u "
                f"[{st['min_stake_usdc']:.2f}u, {st['max_stake_usdc']:.2f}u] | "
                f"平均入场时机=开盘前 {st['avg_entry_secs']:.1f}s"
            )
        if st["avg_spread"] is not None:
            print(f"  实盘盘口平均点差: {st['avg_spread'] * 100:.2f}c")
        if st["regimes"]:
            parts = [
                f"{k}:{v['trades']}({v['roi'] * 100:+.1f}%@{v['avg_ask']:.2f})"
                for k, v in st["regimes"].items()
            ]
            print("  分状态 -> " + " | ".join(parts))
        if st["skip_counts"]:
            print("  跳过统计 -> " + json.dumps(st["skip_counts"], ensure_ascii=False))

    ip = summary.get("inplay_shadow") or {}
    if ip.get("total", 0) > 0:
        lat = ip.get("latency_us") or {}
        print(
            f"\n[盘中最后60秒 Shadow] 总触发={ip['total']} | "
            f"计算延迟 p50={lat.get('p50_compute_us')}us p95={lat.get('p95_compute_us')}us"
        )
        for label, key in (("模块A(跳车+反手)", "module_a"), ("模块B(空窗捡漏)", "module_b")):
            m = ip.get(key) or {}
            if m.get("triggered", 0) > 0:
                print(
                    f"  {label}: 触发={m['triggered']} (已结算={m['settled']}) | "
                    f"捡漏胜率={m['snipe_win_rate'] * 100:.1f}% "
                    f"({m['snipe_wins']}W/{m['snipe_losses']}L) | "
                    f"跳车增量={m['salvage_delta_pnl']:+.3f}u | "
                    f"捡漏PnL={m['snipe_pnl']:+.3f}u | 合计={m['total_pnl']:+.3f}u"
                )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", default="ETH,BTC", help="逗号分隔标的，默认 ETH,BTC")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="输出数据目录")
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=24.0,
        help="运行时长(小时)，0为持续运行",
    )
    parser.add_argument("--stake", type=float, default=10.0, help="基准单笔金额(USDC，默认 10)")
    parser.add_argument(
        "--sizing-mode",
        choices=("dynamic", "fixed", "kelly"),
        default="dynamic",
        help="仓位模式: dynamic(10u基准动态浮动)/fixed/kelly",
    )
    parser.add_argument("--min-stake-mult", type=float, default=0.40, help="动态仓位最低倍数")
    parser.add_argument("--max-stake-mult", type=float, default=2.20, help="动态仓位最高倍数")
    parser.add_argument("--min-ev", type=float, default=0.02, help="最低净期望 EV 门槛")
    parser.add_argument("--min-ask", type=float, default=0.25, help="最低允许买入 Ask 价格")
    parser.add_argument("--max-ask", type=float, default=0.66, help="最高允许买入 Ask 价格")
    parser.add_argument("--trigger-secs", type=float, default=45.0, help="开盘前开始扫描秒数(<=60)")
    parser.add_argument("--min-secs", type=float, default=1.0, help="开盘前最小缓冲秒数(>=1.0)")
    parser.add_argument(
        "--scan-interval",
        type=float,
        default=1.5,
        help="60s 预热期内扫描间隔(秒)",
    )
    parser.add_argument(
        "--confirm-scans",
        type=int,
        default=2,
        help="防闪断连续确认扫描次数(强信号或最后5秒免等待)",
    )
    parser.add_argument(
        "--instant-ev",
        type=float,
        default=0.045,
        help="达到该净 EV 时单次扫描直接触发下单",
    )
    parser.add_argument("--use-bayesian", action="store_true", help="开启贝叶斯在线校准熔断")
    parser.add_argument("--use-kelly", action="store_true", help="使用四分之一 Kelly 仓位")
    parser.add_argument(
        "--allow-contrarian",
        action="store_true",
        help="允许逆盘口抄底(contrarian，默认关闭)",
    )
    parser.add_argument(
        "--inplay-shadow",
        action="store_true",
        help="开启盘中最后60秒 LightGBM Shadow 模拟（仅模拟，不碰实盘）",
    )
    parser.add_argument(
        "--no-inplay-module-a",
        action="store_true",
        help="关闭盘中模块A（PreOpen 逆风跳车+反手）",
    )
    parser.add_argument(
        "--no-inplay-module-b",
        action="store_true",
        help="关闭盘中模块B（空窗独立尾盘捡漏）",
    )
    parser.add_argument(
        "--inplay-stake",
        type=float,
        default=10.0,
        help="盘中尾盘捡漏单笔模拟金额(USDC，默认 10)",
    )
    parser.add_argument(
        "--telegram",
        action="store_true",
        help="开启 Telegram 异步推送（从环境变量或 .env 读取 TELEGRAM_BOT_TOKEN/CHAT_ID）",
    )
    parser.add_argument(
        "--telegram-include-skips",
        action="store_true",
        help="Telegram 同时推送每个 SKIP 跳过决策（默认只推开仓、盘中触发与结算结果）",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="可选日志文件路径")
    parser.add_argument("--report-only", action="store_true", help="只输出当前模拟盘统计报告")
    args = parser.parse_args(argv)

    if args.report_only:
        print_report(args.data_dir)
        return

    args.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.data_dir / "runner.lock"
    lock_fh = lock_path.open("a+")
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"模拟盘已在运行中（锁文件: {lock_path}）", file=sys.stderr)
        sys.exit(1)

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if args.log_file is not None:
        args.log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file, encoding="utf-8"))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        handlers=handlers,
    )
    logging.Formatter.converter = time.gmtime
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    runner = PreOpenPaperRunner(
        symbols=symbols,
        data_dir=args.data_dir,
        duration_hours=args.duration_hours,
        stake_usdc=args.stake,
        sizing_mode=args.sizing_mode,
        min_stake_mult=args.min_stake_mult,
        max_stake_mult=args.max_stake_mult,
        min_ev=args.min_ev,
        min_ask=args.min_ask,
        max_ask=args.max_ask,
        trigger_secs=args.trigger_secs,
        min_secs_before_open=args.min_secs,
        scan_interval_secs=args.scan_interval,
        confirm_scans=args.confirm_scans,
        instant_ev=args.instant_ev,
        use_bayesian=args.use_bayesian,
        use_kelly=args.use_kelly,
        allow_contrarian=args.allow_contrarian,
        enable_inplay_shadow=args.inplay_shadow,
        enable_inplay_module_a=not args.no_inplay_module_a,
        enable_inplay_module_b=not args.no_inplay_module_b,
        inplay_snipe_usdc=args.inplay_stake,
        enable_telegram=args.telegram,
        telegram_include_skips=args.telegram_include_skips,
    )
    LOG.info(
        "启动 preopen-alpha-5m 只读模拟盘 | symbols=%s | duration=%.2fh | "
        "sizing=%s(base=%.1fu, [%.2fx,%.2fx]) | min_ev=%.3f | ask=[%.2f, %.2f] | "
        "window=T-%.1fs~T-%.1fs (scan=%.1fs, confirm=%d, instant_ev=%.3f) | "
        "allow_contrarian=%s | inplay_shadow=%s(A=%s,B=%s,stake=%.1fu) | telegram=%s(skips=%s)",
        ",".join(symbols),
        args.duration_hours,
        runner.sizing_mode,
        args.stake,
        args.min_stake_mult,
        args.max_stake_mult,
        args.min_ev,
        args.min_ask,
        args.max_ask,
        args.trigger_secs,
        args.min_secs,
        args.scan_interval,
        args.confirm_scans,
        args.instant_ev,
        args.allow_contrarian,
        args.inplay_shadow,
        not args.no_inplay_module_a,
        not args.no_inplay_module_b,
        args.inplay_stake,
        runner.notifier.enabled,
        args.telegram_include_skips,
    )
    for sym, info in runner._models_summary().items():
        LOG.info(
            "模型[%s]: v%s | %d特征 | l2=%s | hl=%sd | cont=%s | 训练=%s~%s (%s行, n_eff=%s)",
            sym,
            info["version"],
            info["n_features"],
            info["l2"],
            info["half_life_days"],
            info["cont_alpha"],
            info["train_start"],
            info["train_end"],
            info["train_rows"],
            info["n_eff"],
        )
    if runner.enable_inplay_shadow:
        for sym, im in runner.inplay_models.items():
            LOG.info(
                "盘中模型[%s]: v%s | %d特征 | trees=%s | cal=(%s,%+.4f) | val_LL=%.5f->%.5f",
                sym,
                im.get("version"),
                len(im.get("features", ())),
                im.get("tree_counts"),
                im.get("cal_a"),
                float(im.get("cal_b", 0.0)),
                float(im.get("val_logloss_base_twap", 0.0)),
                float(im.get("val_logloss_lgbm", 0.0)),
            )
    asyncio.run(runner.run())
    print_report(args.data_dir)


if __name__ == "__main__":
    main()
