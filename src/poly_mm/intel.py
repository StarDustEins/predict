"""Async multi-exchange market intelligence hub & shared medium-horizon math.

Built on ``httpx.AsyncClient`` and ``pydantic`` to avoid reinventing HTTP/validation
plumbing. Runs non-blockingly on the main asyncio loop alongside NautilusTrader:

- Binance Spot 1m closed klines -> live ``spot_rv_60m_bps``, ``btc_ret_5m_bps``,
  ``spot_ofi_{5m,15m,1h}``, plus periodic sync into ``HarMr1hTracker`` so ``ofi_1h``
  and Parkinson H/L never degrade after 1 hour of uptime.
- Binance USD-M Futures 1m closed klines -> ``perp_ofi_{5m,15m}``, ``perp_spot_basis_bps``,
  and ``dbasis_5m_bps``.
- Deribit public DVOL (1m) -> forward implied volatility ``dvol_1m_bps`` and
  ``iv_rv60_ratio = dvol_1m_bps / spot_rv_60m_bps``.
- Coinbase Exchange ``BTC-USD`` 1m candles -> rolling 4h ``cb_prem_z_4h`` (asymmetric
  US institutional flow confirmation for 15m Up-leads).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
    from poly_mm.state_machine import BookTop
    from poly_mm.storage import TradeStore

logger = logging.getLogger(__name__)

_NS_PER_SEC = 1_000_000_000
_NS_PER_MS = 1_000_000
_MS_PER_MIN = 60_000
_SQRT_MIN_PER_YEAR = math.sqrt(525_600.0)

BINANCE_SPOT_KLINES_URL = "https://api.binance.com/api/v3/klines"
BINANCE_SPOT_FALLBACK_KLINES_URL = "https://data-api.binance.vision/api/v3/klines"
BINANCE_PERP_KLINES_URL = "https://fapi.binance.com/fapi/v1/klines"
DERIBIT_DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/{pair}/candles"

# Exact algebraic coefficients (2j-1)!! / (2j)!! for Student-t(df=12) CDF (A&S 26.7.3)
_T12_COEFFS: tuple[float, ...] = (1.0, 0.5, 0.375, 0.3125, 0.2734375, 0.24609375)


def student_t_cdf_df12(t: float) -> float:
    """Exact closed-form Student-t CDF with ``df = 12`` (accurate to ``< 1e-14``)."""
    if not math.isfinite(t):
        return 1.0 if t > 0.0 else 0.0
    nu = 12.0
    t2 = t * t
    x = 1.0 / (1.0 + t2 / nu)
    acc = 0.0
    px = 1.0
    for c in _T12_COEFFS:
        acc += c * px
        px *= x
    cdf = 0.5 + (t / (2.0 * math.sqrt(t2 + nu))) * acc
    return 0.0 if cdf < 0.0 else (1.0 if cdf > 1.0 else cdf)


def book_obi_net(book_up: BookTop, book_dn: BookTop, side: str) -> float | None:
    """Return L1 Polymarket orderbook imbalance in ``[-1, +1]`` favoring ``side``.

    Combines direct bid/ask size imbalance on the target leg with opposite-leg
    pressure (heavy opposite bid or thin opposite ask tilts negative).
    Returns ``None`` when neither side reports non-zero top-of-book sizes.
    """
    fav, opp = (book_up, book_dn) if side == "Up" else (book_dn, book_up)
    fav_tot = max(0.0, float(fav.bid_size)) + max(0.0, float(fav.ask_size))
    opp_tot = max(0.0, float(opp.bid_size)) + max(0.0, float(opp.ask_size))
    if fav_tot <= 1e-9 and opp_tot <= 1e-9:
        return None
    fav_obi = ((fav.bid_size - fav.ask_size) / fav_tot) if fav_tot > 1e-9 else 0.0
    opp_obi = ((opp.bid_size - opp.ask_size) / opp_tot) if opp_tot > 1e-9 else 0.0
    if fav_tot > 1e-9 and opp_tot > 1e-9:
        return 0.5 * (fav_obi - opp_obi)
    return fav_obi if fav_tot > 1e-9 else -opp_obi


def odds_and_kelly_shares(
    *,
    base_shares: float,
    min_shares: float,
    actual_ask: float,
    ref_entry_price: float = 0.80,
    ev: float | None = None,
    eff_ask: float | None = None,
    kelly_fraction: float = 0.0,
    kelly_ref_risk_pct: float = 0.15,
    odds_aware: bool = True,
    step: float = 1.0,
) -> float:
    """Scale order clip by odds-aware notional cap and optional fractional Kelly.

    Never exceeds ``base_shares`` and never drops below ``min(min_shares, base_shares)``.
    """
    cap = max(0.0, float(base_shares))
    floor_sh = min(cap, max(0.0, float(min_shares)))
    if cap <= floor_sh + 1e-9:
        return cap

    mult = 1.0
    if odds_aware and actual_ask > 1e-6 and ref_entry_price > 1e-6 and actual_ask > ref_entry_price:
        mult = min(mult, ref_entry_price / actual_ask)

    if kelly_fraction > 0.0 and ev is not None and eff_ask is not None and eff_ask < 0.995:
        f_star = max(0.0, float(ev) / max(0.01, 1.0 - float(eff_ask)))
        k_mult = (kelly_fraction * f_star) / max(0.01, kelly_ref_risk_pct)
        mult = min(mult, max(0.45, min(1.0, k_mult)))

    raw = cap * mult
    if step > 0.0:
        raw = math.floor(raw / step + 1e-9) * step
    return max(floor_sh, min(cap, round(raw, 4)))


def compute_calibrated_kelly_shares(
    *,
    equity_usdc: float,
    free_usdc: float,
    peak_equity_usdc: float,
    ask: float,
    ask_size: float | None,
    p_model: float,
    taker_fee_theta: float,
    kelly_fraction: float = 0.25,
    edge_shrink: float = 0.65,
    edge_cap: float = 0.075,
    adverse_ev_threshold: float = 0.16,
    adverse_ev_floor: float = 0.035,
    max_single_risk_pct: float = 0.10,
    free_reserve_pct: float = 0.05,
    min_order_shares: float = 5.0,
    max_order_shares: float = 40.0,
    is_underdog: bool | None = None,
    cppi_enabled: bool = True,
) -> float:
    """Compute share size using Capped-Edge Calibrated Fractional Kelly with CPPI brake.

    Unlike :func:`odds_and_kelly_shares` (which only scales down from a fixed clip),
    this sizer scales UP on high-EV underdogs and DOWN on expensive favorites while
    capping extreme model EV gaps against adverse selection and enforcing Polymarket
    minimum share counts, L1 book depth, cash reserve, and drawdown brakes.
    """
    eq = float(equity_usdc)
    free = float(free_usdc)
    px = float(ask)
    p_mod = float(p_model)
    theta = max(0.0, float(taker_fee_theta))
    k_frac = float(kelly_fraction)
    min_sh = max(1.0, float(min_order_shares))
    max_sh = float(max_order_shares)

    if (
        not (
            math.isfinite(eq)
            and math.isfinite(free)
            and math.isfinite(px)
            and math.isfinite(p_mod)
            and math.isfinite(k_frac)
        )
        or eq <= 0.0
        or free <= 0.0
        or px <= 0.0
        or px >= 1.0
        or k_frac <= 0.0
        or max_sh < min_sh - 1e-9
    ):
        return 0.0

    # 1. Fee-adjusted effective cost per share
    c_eff = px + theta * px * (1.0 - px)
    if not math.isfinite(c_eff) or c_eff <= 0.0 or c_eff >= 0.995:
        return 0.0

    # 2. Raw fee-adjusted edge
    raw_ev = p_mod - c_eff
    if not math.isfinite(raw_ev) or raw_ev <= 0.0:
        return 0.0

    # 3. Adverse-selection cap + conservative edge shrinkage
    underdog = (px < 0.50) if is_underdog is None else bool(is_underdog)
    if underdog and adverse_ev_threshold > 0.0 and raw_ev > adverse_ev_threshold:
        eff_edge = min(edge_cap, adverse_ev_floor)
    else:
        eff_edge = min(edge_cap, edge_shrink * raw_ev)
    if eff_edge <= 0.0:
        return 0.0

    # 4-5. Calibrated win probability & full binary Kelly fraction
    q_cal = min(0.985, c_eff + eff_edge)
    f_star = max(0.0, (q_cal - c_eff) / (1.0 - c_eff))
    if f_star <= 0.0:
        return 0.0

    # 6. CPPI asymmetric drawdown brake from HWM equity
    peak = max(float(peak_equity_usdc) if math.isfinite(peak_equity_usdc) else 0.0, eq, 1e-9)
    dd = max(0.0, 1.0 - eq / peak)
    if cppi_enabled:
        if dd >= 0.22 - 1e-12:
            dd_mult = 0.40
        elif dd >= 0.14 - 1e-12:
            dd_mult = 0.65
        elif dd >= 0.08 - 1e-12:
            dd_mult = 0.85
        else:
            dd_mult = 1.0
    else:
        dd_mult = 1.0

    # 7-9. Risk budget & usable cash clamp
    kelly_risk_pct = k_frac * dd_mult * f_star
    risk_pct = min(max_single_risk_pct, kelly_risk_pct)
    usable_cash = max(0.0, free - max(0.0, free_reserve_pct) * eq)
    max_allowed_stake = min(max_single_risk_pct * eq, usable_cash)
    dollar_stake = min(risk_pct * eq, usable_cash)
    if dollar_stake <= 0.0 and max_allowed_stake <= 0.0:
        return 0.0

    # 10. Integer share granularity with bounded min_order_shares floor
    raw_shares = float(math.floor(dollar_stake / c_eff + 1e-9))
    if raw_shares < min_sh - 1e-9:
        min_sh_int = float(math.ceil(min_sh - 1e-9))
        if (
            min_sh_int * c_eff <= max_allowed_stake + 1e-9
            and eff_edge > 0.0
            and kelly_risk_pct >= 0.015 - 1e-12
        ):
            shares = min_sh_int
        else:
            return 0.0
    else:
        shares = raw_shares

    # 11. Max order cap & L1 ask_size liquidity cap
    shares = min(shares, float(math.floor(max_sh + 1e-9)))
    if ask_size is not None and math.isfinite(ask_size) and ask_size > 0.0:
        shares = min(shares, float(math.floor(float(ask_size) + 1e-9)))
    if shares < min_sh - 1e-9:
        return 0.0

    return float(shares)


class MarketIntelConfig(BaseModel):
    """Configuration for the background multi-exchange ``MarketIntelHub``."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    symbol: str = "BTC"
    extra_symbols: list[str] = Field(default_factory=list)
    binance_poll_sec: float = Field(default=15.0, ge=5.0, le=300.0)
    dvol_poll_sec: float = Field(default=30.0, ge=10.0, le=600.0)
    coinbase_poll_sec: float = Field(default=30.0, ge=10.0, le=600.0)
    record_interval_sec: float = Field(default=30.0, ge=5.0, le=600.0)
    http_timeout_sec: float = Field(default=8.0, ge=1.0, le=30.0)
    stale_ttl_sec: float = Field(default=180.0, ge=30.0, le=3600.0)


@dataclass(frozen=True, slots=True)
class MarketIntelSnapshot:
    """Immutable point-in-time snapshot of external medium-horizon signals."""

    ts_ns: int = 0
    symbol: str = "BTC"
    binance_ts_ns: int = 0
    dvol_ts_ns: int = 0
    coinbase_ts_ns: int = 0
    spot_close: float | None = None
    perp_close: float | None = None
    coinbase_close: float | None = None
    spot_rv_60m_bps: float | None = None
    btc_ret_5m_bps: float | None = None
    spot_ofi_5m: float | None = None
    spot_ofi_15m: float | None = None
    spot_ofi_1h: float | None = None
    perp_ofi_5m: float | None = None
    perp_ofi_15m: float | None = None
    perp_spot_basis_bps: float | None = None
    dbasis_5m_bps: float | None = None
    dvol_pct: float | None = None
    dvol_1m_bps: float | None = None
    iv_rv60_ratio: float | None = None
    coinbase_prem_bps: float | None = None
    cb_prem_z_4h: float | None = None
    eff_vol_bps: float | None = None
    er_30m: float | None = None
    vol_regime: Literal["NORMAL", "ELEVATED", "EXTREME"] = "NORMAL"

    def is_binance_fresh(self, now_ns: int, ttl_sec: float = 180.0) -> bool:
        return (
            self.binance_ts_ns > 0
            and (now_ns - self.binance_ts_ns) <= int(ttl_sec * _NS_PER_SEC)
        )

    def is_dvol_fresh(self, now_ns: int, ttl_sec: float = 300.0) -> bool:
        return self.dvol_ts_ns > 0 and (now_ns - self.dvol_ts_ns) <= int(ttl_sec * _NS_PER_SEC)

    def is_coinbase_fresh(self, now_ns: int, ttl_sec: float = 300.0) -> bool:
        return (
            self.coinbase_ts_ns > 0
            and (now_ns - self.coinbase_ts_ns) <= int(ttl_sec * _NS_PER_SEC)
        )


def _compute_ofi(bars: list[tuple[int, float, float, float]], window: int) -> float | None:
    """Compute volume-weighted taker buy imbalance ``(tbuy / vol) - 0.5`` over last ``window``."""
    sl = bars[-window:] if len(bars) >= window else bars
    if not sl:
        return None
    vol = sum(b[2] for b in sl)
    if vol <= 1e-12:
        return None
    tbuy = sum(b[3] for b in sl)
    return max(-0.5, min(0.5, (tbuy / vol) - 0.5))


def _compute_rv_bps(closes: list[float], window: int) -> float | None:
    if len(closes) < 6:
        return None
    sl = closes[-(window + 1) :] if len(closes) > window else closes
    lr2: list[float] = []
    for i in range(1, len(sl)):
        if sl[i - 1] > 0.0 and sl[i] > 0.0:
            r = math.log(sl[i] / sl[i - 1])
            lr2.append(r * r)
    if len(lr2) < 5:
        return None
    return math.sqrt(sum(lr2) / len(lr2)) * 1e4


def _compute_efficiency_ratio(closes: list[float], window: int = 30) -> float | None:
    """Strictly causal Kaufman Efficiency Ratio ``|net_log_ret| / sum(|1m_log_ret|)``."""
    if len(closes) < window + 1:
        return None
    sl = closes[-(window + 1) :]
    if sl[0] <= 0.0 or sl[-1] <= 0.0:
        return None
    path = 0.0
    for i in range(1, len(sl)):
        if sl[i - 1] > 0.0 and sl[i] > 0.0:
            path += abs(math.log(sl[i] / sl[i - 1]))
    if path <= 1e-12:
        return 0.0
    net = abs(math.log(sl[-1] / sl[0]))
    return max(0.0, min(1.0, net / path))


class VolRegimeGovernor:
    """Anti-overfit, self-healing 3-state volatility regime controller with hysteresis.

    Thresholds are anchored to 60-day BTC empirical percentiles (p85 ≈ 9.0, p90 ≈ 11.5 bp/m)
    using blended ``eff_vol_bps = 0.65 * rv60 + 0.35 * dvol_1m`` plus 30m Kaufman
    Efficiency Ratio (``er_30m``) to separate choppy whipsaw from clean trends.
    Automatically self-heals ``EXTREME -> ELEVATED -> NORMAL`` via Schmitt-trigger
    hysteresis whenever volatility cools.
    """

    def __init__(
        self,
        *,
        elevated_enter_bps: float = 9.0,
        elevated_exit_bps: float = 8.0,
        extreme_enter_bps: float = 11.5,
        extreme_exit_bps: float = 10.0,
        chop_extreme_bps: float = 10.5,
        chop_er_thresh: float = 0.12,
    ) -> None:
        self.elevated_enter_bps = elevated_enter_bps
        self.elevated_exit_bps = elevated_exit_bps
        self.extreme_enter_bps = extreme_enter_bps
        self.extreme_exit_bps = extreme_exit_bps
        self.chop_extreme_bps = chop_extreme_bps
        self.chop_er_thresh = chop_er_thresh
        self.state: Literal["NORMAL", "ELEVATED", "EXTREME"] = "NORMAL"

    def update(
        self,
        eff_vol_bps: float | None,
        er_30m: float | None = None,
    ) -> Literal["NORMAL", "ELEVATED", "EXTREME"]:
        if eff_vol_bps is None or not math.isfinite(eff_vol_bps):
            return self.state
        is_chop = er_30m is not None and er_30m < self.chop_er_thresh
        hit_extreme = eff_vol_bps >= self.extreme_enter_bps or (
            is_chop and eff_vol_bps >= self.chop_extreme_bps
        )
        if self.state == "NORMAL":
            if hit_extreme:
                self.state = "EXTREME"
            elif eff_vol_bps >= self.elevated_enter_bps:
                self.state = "ELEVATED"
        elif self.state == "ELEVATED":
            if hit_extreme:
                self.state = "EXTREME"
            elif eff_vol_bps <= self.elevated_exit_bps:
                self.state = "NORMAL"
        else:  # EXTREME -> self-heal once turbulence cools below exit band
            if eff_vol_bps <= self.elevated_exit_bps:
                self.state = "NORMAL"
            elif eff_vol_bps <= self.extreme_exit_bps and not (
                is_chop and eff_vol_bps >= self.chop_extreme_bps
            ):
                self.state = "ELEVATED"
        return self.state


def vol_regime_adjustments(
    snap: MarketIntelSnapshot | None,
    now_ns: int,
    *,
    ttl_sec: float = 300.0,
    elevated_min_price_add: float = 0.04,
    elevated_size_mult: float = 0.65,
    extreme_min_price_add: float = 0.07,
    extreme_size_mult: float = 0.50,
    extreme_max_tau_sec: float | None = None,
    chop_er_thresh: float = 0.12,
) -> tuple[float, float, float | None, Literal["NORMAL", "ELEVATED", "EXTREME"]]:
    """Return ``(min_price_add, size_mult, max_tau_sec, regime)`` with fail-open safety."""
    if snap is None or not (
        snap.is_binance_fresh(now_ns, ttl_sec) or snap.is_dvol_fresh(now_ns, ttl_sec)
    ):
        return (0.0, 1.0, None, "NORMAL")
    regime = snap.vol_regime
    if regime == "NORMAL":
        return (0.0, 1.0, None, "NORMAL")
    if regime == "ELEVATED":
        is_chop = snap.er_30m is not None and snap.er_30m < chop_er_thresh
        px_add = elevated_min_price_add + (0.02 if is_chop else 0.0)
        sz_mult = max(0.45, elevated_size_mult - (0.15 if is_chop else 0.0))
        return (px_add, sz_mult, None, "ELEVATED")
    return (extreme_min_price_add, max(0.40, extreme_size_mult), extreme_max_tau_sec, "EXTREME")


class MarketIntelHub:
    """Non-blocking async poller aggregating Deribit DVOL, Binance Spot/Perp, and Coinbase."""

    def __init__(
        self,
        config: MarketIntelConfig | None = None,
        *,
        binance_proxy_url: str | None = None,
        store: TradeStore | None = None,
    ) -> None:
        self.config = config or MarketIntelConfig()
        self.binance_proxy_url = binance_proxy_url
        self.store = store
        self._symbol = self.config.symbol.strip().upper().removesuffix("USDT")
        self._tracked_symbols: list[str] = [self._symbol]
        for raw_sym in self.config.extra_symbols:
            clean = raw_sym.strip().upper().removesuffix("USDT")
            if clean and clean not in self._tracked_symbols:
                self._tracked_symbols.append(clean)
        self._har_trackers: list[HarMr1hTracker] = []
        self._har_trackers_by_sym: dict[str, list[HarMr1hTracker]] = {
            self._symbol: self._har_trackers
        }
        self._snapshot = MarketIntelSnapshot(symbol=self._symbol)

        # Rolling closed 1m stores keyed by open_time_ms: (open_ms, close, vol, tbuy)
        self._spot_bars: dict[int, tuple[int, float, float, float]] = {}
        self._perp_bars: dict[int, tuple[int, float, float, float]] = {}
        self._spot_bars_by_sym: dict[str, dict[int, Closed1mBar]] = {
            sym: {} for sym in self._tracked_symbols
        }
        self._perp_bars_by_sym: dict[str, dict[int, tuple[int, float, float, float]]] = {
            self._symbol: self._perp_bars
        }
        for sym in self._tracked_symbols:
            self._perp_bars_by_sym.setdefault(sym, {})
        self._cb_closes: dict[int, float] = {}
        self._dvol_pct: float | None = None
        self._binance_ts_ns: int = 0
        self._dvol_ts_ns: int = 0
        self._coinbase_ts_ns: int = 0
        self._last_record_mono: float = 0.0
        self._basis_hist: deque[tuple[int, float]] = deque(maxlen=60)
        self._vol_governor = VolRegimeGovernor()

    def ensure_symbol(self, symbol: str) -> str:
        """Ensure ``symbol`` (e.g. ``ETH``, ``SOL``) is polled for Spot & Perp 1m bars."""
        clean = symbol.strip().upper().removesuffix("USDT")
        if not clean:
            return self._symbol
        if clean not in self._tracked_symbols:
            self._tracked_symbols.append(clean)
        self._spot_bars_by_sym.setdefault(clean, {})
        self._perp_bars_by_sym.setdefault(clean, {})
        self._har_trackers_by_sym.setdefault(clean, [])
        return clean

    @property
    def tracked_symbols(self) -> tuple[str, ...]:
        return tuple(self._tracked_symbols)

    def register_har_tracker(
        self,
        tracker: HarMr1hTracker,
        *,
        symbol: str | None = None,
    ) -> None:
        clean = self.ensure_symbol(symbol) if symbol is not None else self._symbol
        bucket = self._har_trackers_by_sym.setdefault(clean, [])
        if tracker not in bucket:
            bucket.append(tracker)

    def seed_perp_bars(
        self,
        symbol: str,
        bars: list[tuple[int, float, float, float]],
    ) -> None:
        """Seed closed 1m perp bars ``(open_ms, close, vol, tbuy)`` for tests/warmup."""
        clean = self.ensure_symbol(symbol)
        target = self._perp_bars_by_sym[clean]
        for row in bars:
            target[int(row[0])] = (int(row[0]), float(row[1]), float(row[2]), float(row[3]))

    def seed_spot_bars(self, symbol: str, bars: list[Closed1mBar]) -> None:
        """Seed closed 1m spot ``Closed1mBar``s for tests/warmup."""
        clean = self.ensure_symbol(symbol)
        target = self._spot_bars_by_sym[clean]
        for b in bars:
            target[b.open_ms] = b
            if clean == self._symbol:
                self._spot_bars[b.open_ms] = (b.open_ms, b.close, b.volume, b.taker_buy_base)

    def causal_spot_bars(self, symbol: str, ts_ns: int) -> list[Closed1mBar]:
        """Return strictly closed 1m spot bars (``close_ns <= ts_ns``) for ``symbol``."""
        clean = symbol.strip().upper().removesuffix("USDT")
        mapping = self._spot_bars_by_sym.get(clean)
        if not mapping:
            return []
        return [
            mapping[k]
            for k in sorted(mapping.keys())
            if mapping[k].close_ns <= ts_ns
        ]

    def causal_perp_bars(
        self,
        symbol: str,
        ts_ns: int,
    ) -> list[tuple[int, float, float, float]]:
        """Return strictly closed 1m perp bars ``(open_ms, close, vol, tbuy)``."""
        clean = symbol.strip().upper().removesuffix("USDT")
        mapping = self._perp_bars_by_sym.get(clean)
        if not mapping:
            return []
        return [
            mapping[k]
            for k in sorted(mapping.keys())
            if (k + _MS_PER_MIN) * _NS_PER_MS <= ts_ns
        ]

    def snapshot(self) -> MarketIntelSnapshot:
        return self._snapshot

    def set_snapshot_for_test(self, snap: MarketIntelSnapshot) -> None:
        """Inject a deterministic snapshot in unit tests."""
        self._snapshot = snap

    def _make_client(self, *, use_binance_proxy: bool = False) -> httpx.AsyncClient:
        proxy = self.binance_proxy_url if use_binance_proxy else None
        return httpx.AsyncClient(
            timeout=self.config.http_timeout_sec,
            proxy=proxy,
            headers={"User-Agent": "poly-mm-intel/1.0", "Accept": "application/json"},
        )

    async def _poll_binance_symbol(
        self,
        client: httpx.AsyncClient,
        symbol: str,
        *,
        limit: int,
        now_ms: int,
        now_ns: int,
    ) -> bool:
        from poly_mm.har_mr_1h import parse_binance_1m_klines

        pair = f"{symbol}USDT"
        kline_params = {"symbol": pair, "interval": "1m", "limit": limit}
        spot_resp, perp_resp = await asyncio.gather(
            client.get(BINANCE_SPOT_KLINES_URL, params=kline_params),
            client.get(BINANCE_PERP_KLINES_URL, params=kline_params),
            return_exceptions=True,
        )
        # Fallback to data-api.binance.vision on regional 451 / transient spot failure
        if not (isinstance(spot_resp, httpx.Response) and spot_resp.status_code == 200):
            try:
                spot_resp = await client.get(
                    BINANCE_SPOT_FALLBACK_KLINES_URL,
                    params=kline_params,
                )
            except Exception as exc:
                logger.debug("Intel Binance spot fallback failed for %s: %s", pair, exc)

        updated = False
        spot_map = self._spot_bars_by_sym.setdefault(symbol, {})
        if isinstance(spot_resp, httpx.Response) and spot_resp.status_code == 200:
            raw_spot = spot_resp.json()
            closed = parse_binance_1m_klines(raw_spot, now_ms=now_ms)
            for b in closed:
                spot_map[b.open_ms] = b
                if symbol == self._symbol:
                    self._spot_bars[b.open_ms] = (b.open_ms, b.close, b.volume, b.taker_buy_base)
            if closed:
                for tracker in self._har_trackers_by_sym.get(symbol, ()):
                    tracker.seed_closed_1m_bars(closed, now_ns=now_ns)
                updated = True
        elif isinstance(spot_resp, Exception):
            logger.debug("Intel Binance spot poll failed for %s: %s", pair, spot_resp)

        perp_map = self._perp_bars_by_sym.setdefault(symbol, {})
        if isinstance(perp_resp, httpx.Response) and perp_resp.status_code == 200:
            raw_perp = perp_resp.json()
            for row in raw_perp:
                if not isinstance(row, list) or len(row) < 10:
                    continue
                open_ms = int(row[0])
                close_ms = int(row[6])
                if close_ms >= now_ms:
                    continue
                perp_map[open_ms] = (
                    open_ms,
                    float(row[4]),
                    float(row[5]),
                    float(row[9]),
                )
            updated = True
        elif isinstance(perp_resp, Exception):
            logger.debug("Intel Binance perp poll failed for %s: %s", pair, perp_resp)
        return updated

    async def poll_binance_once(
        self,
        client: httpx.AsyncClient,
        *,
        limit: int = 10,
    ) -> bool:
        """Fetch latest closed Binance Spot & Perp 1m klines across tracked symbols."""
        now_ms = int(time.time() * 1000)
        now_ns = now_ms * _NS_PER_MS
        results = await asyncio.gather(
            *(
                self._poll_binance_symbol(
                    client,
                    sym,
                    limit=limit,
                    now_ms=now_ms,
                    now_ns=now_ns,
                )
                for sym in self._tracked_symbols
            ),
            return_exceptions=True,
        )
        updated = any(r is True for r in results)
        if updated:
            self._prune_maps()
            self._binance_ts_ns = now_ns
            self._rebuild_snapshot(now_ns)
        return updated

    async def poll_dvol_once(self, client: httpx.AsyncClient) -> bool:
        """Fetch latest Deribit 1m DVOL reading (annualized implied vol %)."""
        now_ms = int(time.time() * 1000)
        now_ns = now_ms * _NS_PER_MS
        params = {
            "currency": self._symbol,
            "resolution": "60",
            "start_timestamp": str(now_ms - 15 * _MS_PER_MIN),
            "end_timestamp": str(now_ms),
        }
        try:
            resp = await client.get(DERIBIT_DVOL_URL, params=params)
            if resp.status_code != 200:
                return False
            data = (resp.json().get("result") or {}).get("data") or []
            if not data:
                return False
            # Pick latest completed/available point; each row is [ts_ms, open, high, low, close]
            latest = data[-1]
            val = float(latest[4])
            if val > 0.0 and math.isfinite(val):
                self._dvol_pct = val
                self._dvol_ts_ns = now_ns
                self._rebuild_snapshot(now_ns)
                return True
        except Exception as exc:
            logger.debug("Intel Deribit DVOL poll failed: %s", exc)
        return False

    async def poll_coinbase_once(
        self,
        client: httpx.AsyncClient,
        *,
        lookback_mins: int = 10,
    ) -> bool:
        """Fetch Coinbase ``BTC-USD`` 1m candles for rolling 4h premium z-score."""
        now_sec = int(time.time())
        now_ns = now_sec * _NS_PER_SEC
        pair = f"{self._symbol}-USD"
        url = COINBASE_CANDLES_URL.format(pair=pair)
        start_iso = time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.gmtime(now_sec - max(5, lookback_mins) * 60),
        )
        end_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_sec))
        try:
            resp = await client.get(
                url,
                params={"granularity": "60", "start": start_iso, "end": end_iso},
            )
            if resp.status_code != 200:
                return False
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                return False
            # Coinbase rows: [time_sec, low, high, open, close, volume] (newest first)
            cur_min_sec = (now_sec // 60) * 60
            added = 0
            for row in rows:
                if not isinstance(row, list) or len(row) < 5:
                    continue
                t_sec = int(row[0])
                if t_sec >= cur_min_sec:
                    continue
                close_px = float(row[4])
                if close_px > 0.0:
                    self._cb_closes[t_sec * 1000] = close_px
                    added += 1
            if added > 0:
                self._prune_maps()
                self._coinbase_ts_ns = now_ns
                self._rebuild_snapshot(now_ns)
                return True
        except Exception as exc:
            logger.debug("Intel Coinbase poll failed: %s", exc)
        return False

    def _prune_maps(self, max_bars: int = 300) -> None:
        all_maps: list[dict[int, Any]] = [self._spot_bars, self._perp_bars, self._cb_closes]
        all_maps.extend(self._spot_bars_by_sym.values())
        all_maps.extend(self._perp_bars_by_sym.values())
        for mapping in all_maps:
            if len(mapping) > max_bars:
                for k in sorted(mapping.keys())[:-max_bars]:
                    mapping.pop(k, None)

    def _rebuild_snapshot(self, now_ns: int) -> None:
        spot_list = [self._spot_bars[k] for k in sorted(self._spot_bars.keys())]
        perp_list = [self._perp_bars[k] for k in sorted(self._perp_bars.keys())]

        spot_close = spot_list[-1][1] if spot_list else None
        perp_close = perp_list[-1][1] if perp_list else None
        spot_closes = [b[1] for b in spot_list]
        rv60 = _compute_rv_bps(spot_closes, 60)

        ret_5m: float | None = None
        if len(spot_closes) >= 6 and spot_closes[-6] > 0.0 and spot_closes[-1] > 0.0:
            ret_5m = math.log(spot_closes[-1] / spot_closes[-6]) * 1e4

        spot_ofi_5m = _compute_ofi(spot_list, 5)
        spot_ofi_15m = _compute_ofi(spot_list, 15)
        spot_ofi_1h = _compute_ofi(spot_list, 60)
        perp_ofi_5m = _compute_ofi(perp_list, 5)
        perp_ofi_15m = _compute_ofi(perp_list, 15)

        basis_bps: float | None = None
        dbasis_5m: float | None = None
        common_sp = sorted(set(self._spot_bars.keys()) & set(self._perp_bars.keys()))
        if common_sp:
            latest_k = common_sp[-1]
            s_px = self._spot_bars[latest_k][1]
            p_px = self._perp_bars[latest_k][1]
            if s_px > 0.0:
                basis_bps = ((p_px / s_px) - 1.0) * 1e4
            if len(common_sp) >= 6:
                prev_k = common_sp[-6]
                s0 = self._spot_bars[prev_k][1]
                p0 = self._perp_bars[prev_k][1]
                if s0 > 0.0 and basis_bps is not None:
                    dbasis_5m = basis_bps - (((p0 / s0) - 1.0) * 1e4)

        dvol_1m_bps: float | None = None
        iv_rv_ratio: float | None = None
        if self._dvol_pct is not None and self._dvol_pct > 0.0:
            dvol_1m_bps = (self._dvol_pct / 100.0) / _SQRT_MIN_PER_YEAR * 1e4
            if rv60 is not None and rv60 > 0.5:
                iv_rv_ratio = dvol_1m_bps / rv60

        eff_vol_bps: float | None = None
        if rv60 is not None and dvol_1m_bps is not None:
            eff_vol_bps = 0.65 * rv60 + 0.35 * dvol_1m_bps
        elif rv60 is not None:
            eff_vol_bps = rv60
        elif dvol_1m_bps is not None:
            eff_vol_bps = dvol_1m_bps
        er_30m = _compute_efficiency_ratio(spot_closes, window=30)
        vol_regime = self._vol_governor.update(eff_vol_bps, er_30m)

        cb_close: float | None = None
        cb_prem_bps: float | None = None
        cb_prem_z_4h: float | None = None
        common_cb = sorted(set(self._spot_bars.keys()) & set(self._cb_closes.keys()))[-240:]
        if common_cb:
            prems: list[float] = []
            for k in common_cb:
                s_px = self._spot_bars[k][1]
                c_px = self._cb_closes[k]
                if s_px > 0.0 and c_px > 0.0:
                    prems.append(((c_px / s_px) - 1.0) * 1e4)
            if prems:
                cb_close = self._cb_closes[common_cb[-1]]
                cb_prem_bps = prems[-1]
                if len(prems) >= 30:
                    mean_p = sum(prems) / len(prems)
                    var_p = sum((v - mean_p) ** 2 for v in prems) / len(prems)
                    std_p = math.sqrt(max(var_p, 1e-12))
                    if std_p > 0.05:
                        cb_prem_z_4h = (cb_prem_bps - mean_p) / std_p

        self._snapshot = MarketIntelSnapshot(
            ts_ns=now_ns,
            symbol=self._symbol,
            binance_ts_ns=self._binance_ts_ns,
            dvol_ts_ns=self._dvol_ts_ns,
            coinbase_ts_ns=self._coinbase_ts_ns,
            spot_close=spot_close,
            perp_close=perp_close,
            coinbase_close=cb_close,
            spot_rv_60m_bps=rv60,
            btc_ret_5m_bps=ret_5m,
            spot_ofi_5m=spot_ofi_5m,
            spot_ofi_15m=spot_ofi_15m,
            spot_ofi_1h=spot_ofi_1h,
            perp_ofi_5m=perp_ofi_5m,
            perp_ofi_15m=perp_ofi_15m,
            perp_spot_basis_bps=basis_bps,
            dbasis_5m_bps=dbasis_5m,
            dvol_pct=self._dvol_pct,
            dvol_1m_bps=dvol_1m_bps,
            iv_rv60_ratio=iv_rv_ratio,
            coinbase_prem_bps=cb_prem_bps,
            cb_prem_z_4h=cb_prem_z_4h,
            eff_vol_bps=eff_vol_bps,
            er_30m=er_30m,
            vol_regime=vol_regime,
        )

    def _maybe_persist_snapshot(self) -> None:
        if self.store is None:
            return
        now_m = time.monotonic()
        if now_m - self._last_record_mono < self.config.record_interval_sec:
            return
        self._last_record_mono = now_m
        snap = self._snapshot
        if snap.ts_ns <= 0:
            return
        self.store.record_intel_snapshot(
            ts_ms=snap.ts_ns // _NS_PER_MS,
            symbol=snap.symbol,
            spot_close=snap.spot_close,
            perp_close=snap.perp_close,
            coinbase_close=snap.coinbase_close,
            spot_rv_60m_bps=snap.spot_rv_60m_bps,
            btc_ret_5m_bps=snap.btc_ret_5m_bps,
            spot_ofi_5m=snap.spot_ofi_5m,
            spot_ofi_15m=snap.spot_ofi_15m,
            spot_ofi_1h=snap.spot_ofi_1h,
            perp_ofi_5m=snap.perp_ofi_5m,
            perp_ofi_15m=snap.perp_ofi_15m,
            perp_spot_basis_bps=snap.perp_spot_basis_bps,
            dbasis_5m_bps=snap.dbasis_5m_bps,
            dvol_pct=snap.dvol_pct,
            dvol_1m_bps=snap.dvol_1m_bps,
            iv_rv60_ratio=snap.iv_rv60_ratio,
            coinbase_prem_bps=snap.coinbase_prem_bps,
            cb_prem_z_4h=snap.cb_prem_z_4h,
        )

    async def warmup_async(self, *, logger_out: Any | None = None) -> MarketIntelSnapshot:
        """Initial 4h parallel warmup so DVOL, Coinbase 4h z, and CVD are live from tick 0."""
        if not self.config.enabled:
            return self._snapshot
        async with (
            self._make_client(use_binance_proxy=True) as bin_client,
            self._make_client(use_binance_proxy=False) as pub_client,
        ):
            await asyncio.gather(
                self.poll_binance_once(bin_client, limit=265),
                self.poll_dvol_once(pub_client),
                self.poll_coinbase_once(pub_client, lookback_mins=250),
                return_exceptions=True,
            )
        self._maybe_persist_snapshot()
        snap = self._snapshot
        sym_counts = ",".join(
            f"{s}:s{len(self._spot_bars_by_sym.get(s, {}))}"
            f"/p{len(self._perp_bars_by_sym.get(s, {}))}"
            for s in self._tracked_symbols
        )
        msg = (
            f"[MarketIntelHub] Warmup {self._symbol} [{sym_counts}]: "
            f"rv60={snap.spot_rv_60m_bps or 0.0:.2f}bp "
            f"dvol={snap.dvol_pct or 0.0:.1f}%({snap.dvol_1m_bps or 0.0:.2f}bp) "
            f"iv/rv={snap.iv_rv60_ratio or 0.0:.2f} "
            f"cb_z4h={snap.cb_prem_z_4h if snap.cb_prem_z_4h is not None else float('nan'):+.2f} "
            f"p_ofi15={snap.perp_ofi_15m if snap.perp_ofi_15m is not None else float('nan'):+.3f}"
        )
        if logger_out is not None and hasattr(logger_out, "info"):
            logger_out.info(msg)
        else:
            logger.info(msg)
        return snap

    async def run_loop(self) -> None:
        """Background non-blocking poll loop managed by ``MultiStrategyRuntime``."""
        if not self.config.enabled:
            return
        last_bin = time.monotonic()
        last_dvol = time.monotonic()
        last_cb = time.monotonic()
        async with (
            self._make_client(use_binance_proxy=True) as bin_client,
            self._make_client(use_binance_proxy=False) as pub_client,
        ):
            while True:
                await asyncio.sleep(5.0)
                now_m = time.monotonic()
                tasks: list[Any] = []
                if now_m - last_bin >= self.config.binance_poll_sec:
                    last_bin = now_m
                    tasks.append(self.poll_binance_once(bin_client, limit=8))
                if now_m - last_dvol >= self.config.dvol_poll_sec:
                    last_dvol = now_m
                    tasks.append(self.poll_dvol_once(pub_client))
                if now_m - last_cb >= self.config.coinbase_poll_sec:
                    last_cb = now_m
                    tasks.append(self.poll_coinbase_once(pub_client, lookback_mins=10))
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
                    self._maybe_persist_snapshot()
