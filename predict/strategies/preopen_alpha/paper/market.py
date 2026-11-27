"""Live orderbook trackers, kline helpers, and microstructure math."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from ..execution import DepthLevel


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

    def is_crossed(self) -> bool:
        bb = self.best_bid()
        ba = self.best_ask()
        return bb is not None and ba is not None and bb >= ba - 1e-9


def books_are_consistent(up_book: LiveBook | None, dn_book: LiveBook | None) -> bool:
    """Detect crossed or desynced Polymarket UP/DOWN CLOB books from dropped WS deltas."""
    if up_book is None or dn_book is None:
        return False
    if up_book.is_crossed() or dn_book.is_crossed():
        return False
    ub = up_book.best_bid()
    ua = up_book.best_ask()
    db = dn_book.best_bid()
    da = dn_book.best_ask()
    if ua is not None and da is not None:
        ask_sum = ua + da
        if ask_sum < 0.98 or ask_sum > 1.15:
            return False
    if ub is not None and db is not None:
        bid_sum = ub + db
        if bid_sum > 1.02:
            return False
    return True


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

