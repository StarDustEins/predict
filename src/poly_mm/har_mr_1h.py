"""Strictly causal, 100% Buy-Only BTC 1h HAR-Parkinson + Merton Jump + Pre-Open MR engine.

Implements the OOS-validated BTC 1h Capped-FAK Taker architecture from
``docs/research/btc1h_alpha_report.md`` with exact Train-fitted constants from
``scripts/btc1h_alpha_lab.py``:

1. **HAR-Parkinson Log-Volatility** (``rv_15m``, ``rv_60m``, ``rv_240m``, ``rv_1440m``,
   ``pk_60m``, ``pk_240m``, ``utc_hr_mult``), strictly causal on closed 1m bars.
2. **Intra-Hour Effective Variance Time** (``eff_tau_min``) with exact piecewise-linear
   intra-minute interpolation over the 60-element Train-fitted minute variance profile.
3. **Merton 2-Component Jump-Diffusion + Pre-Open Mean-Reversion** (strictly lagged
   ``c[i-1]`` with zero overlap with ``o[i]``, negative ``beta_mr``).
4. **Capped-FAK Taker Execution** (``theta = 0.01``) with funding-hour exclusion
   (``00/08/16 UTC``), zero Binance micro-cancels (``on_spot_tick`` always returns ``[]``),
   strictly zero SELL orders, and fail-open degradation to Pure-Poly 1h when spot feeds
   are stale or missing.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.intel import (
    MarketIntelSnapshot,
    book_obi_net,
    odds_and_kelly_shares,
    student_t_cdf_df12,
)

NS_PER_MS = 1_000_000
NS_PER_SEC = 1_000_000_000
MS_PER_MIN = 60_000
MS_PER_HOUR = 3_600_000
_LN2_4 = 4.0 * math.log(2.0)
_SQRT2 = math.sqrt(2.0)

_TICK = 0.01
_DUST = 1.0
_DESYNC_THR = 0.015
_LEAD_FLIP_DB = 0.04
_MERGE_POLL_NS = 15_000_000_000
_TAKER_INFLIGHT_NS = 1_500_000_000
_CLEAN_OPEN_MAX_LAG_MS = 5_000

DEFAULT_BINANCE_REST_BASES: tuple[str, ...] = (
    "https://api.binance.com",
    "https://data-api.binance.vision",
)

# ---------------------------------------------------------------------------
# Exact Train-fitted constants from scripts/btc1h_alpha_lab.py
# (Train = 2024-11-26..2025-11-30, 8,842 complete 1h BTC windows; zero OOS leak)
# ---------------------------------------------------------------------------

# Order: (const, log_rv_15m, log_rv_60m, log_rv_240m, log_rv_1440m,
#         log_pk_60m, log_pk_240m, log_utc_hr_mult)
HAR_MERTON_WEIGHTS: tuple[float, ...] = (
    -1.3117370380436935,
    0.2338647614112477,
    -0.16099227783075165,
    -0.07284515674806208,
    0.15700071949555583,
    0.49475376488462947,
    0.16463700740823445,
    0.2795357664756626,
)

UTC_HOUR_VOL_MULT: tuple[float, ...] = (
    1.0108639702489794,
    1.1144259201431264,
    0.9491812766904997,
    0.7616195874869857,
    0.7518905971799903,
    0.7241371069020959,
    0.9363656609253991,
    0.8131874201864804,
    0.7918254786272068,
    0.7443734128571914,
    0.6909296882323702,
    0.730670444029124,
    0.7845644016689307,
    1.1856661727896658,
    1.5377019960549063,
    1.4416815747006893,
    1.1463983129722664,
    1.4154885181894945,
    1.030672009778308,
    1.0381989734373331,
    0.9633011798600267,
    0.9770730610151631,
    0.9936772515568599,
    0.8017328410595135,
)

MIN_VAR_RATIO_BY_MIN: tuple[float, ...] = (
    1.2992788175782641,
    1.085015087563664,
    1.1123373679880344,
    1.0301295192763675,
    0.9900343121160939,
    1.2806416743105056,
    1.062077271142152,
    1.0940584476489519,
    0.9826169536798899,
    0.8689749350916749,
    1.012711883423941,
    0.9718001263236106,
    0.9206918868660358,
    0.8694174186923841,
    0.7617358830255467,
    1.0859333975125,
    1.2357184796052942,
    1.0261047150356908,
    0.9939659588136878,
    1.452753316934148,
    1.1060163240190168,
    1.125526899889722,
    0.9016952780369379,
    0.8597803462212141,
    0.7711993426953169,
    0.9831748598543668,
    0.9088614272170462,
    0.9134215659733628,
    1.152789964042007,
    0.7046634616987371,
    1.5409634605956204,
    1.4189922994792608,
    1.11026312608997,
    1.1133353278346307,
    1.022913328384985,
    1.1470405103950887,
    1.175659139079724,
    1.0946066144702298,
    0.9558789135854022,
    1.0109255941457662,
    1.0829959592268896,
    0.9687362979309733,
    0.8858543613080653,
    0.865726876099852,
    0.8160021306093159,
    1.126831559211034,
    1.0714492573688084,
    0.9575840948482922,
    0.9955206644345788,
    0.9730875894624531,
    0.9989777136362052,
    0.9484723183021182,
    0.8650331523902208,
    0.7799844110073787,
    0.7428367414744107,
    0.8567773470083094,
    0.9070514882609029,
    0.7091384961498003,
    0.6748216763132795,
    0.619412628620271,
)

EFF_TAU_BY_MIN: tuple[float, ...] = tuple(
    sum(MIN_VAR_RATIO_BY_MIN[m:]) for m in range(60)
)

PRE_OPEN_MR_STATS: dict[str, tuple[float, float]] = {
    "r_0_15": (-0.0033064974787565247, 0.9379777564240113),
    "r_15_60": (0.007747631820794877, 0.9751581227800056),
    "r_60_240": (0.03308115042618252, 0.8946214825104405),
    "ofi_1h": (-0.019016029633874314, 0.08102064412567962),
    "mr_comp": (-0.00016411443890051598, 0.5627013254143596),
}

PRE_OPEN_MR_WEIGHTS: dict[str, float] = {
    "r_0_15": 0.30,
    "r_15_60": 0.20,
    "r_60_240": 0.30,
    "ofi_1h": 0.20,
}

# Fallback Parkinson/RV calibration ratios from Train (used only if tick-only bars have H==L)
_PK60_TO_RV60_FALLBACK = 0.797
_PK240_TO_RV240_FALLBACK = 0.833


# ---------------------------------------------------------------------------
# Pure mathematical helpers (zero numpy/scipy runtime dependency)
# ---------------------------------------------------------------------------


def norm_cdf(z: float) -> float:
    """Standard normal CDF accurate to machine precision."""
    return 0.5 * math.erfc(-z / _SQRT2)


def merton_cdf(z: float, q_jump: float = 0.0535, s_jump: float = 2.231) -> float:
    """2-component scale-mixture-of-normals Merton jump-diffusion binary CDF."""
    return (1.0 - q_jump) * norm_cdf(z) + q_jump * norm_cdf(z / s_jump)


def eff_tau_min(t_rel_sec: float, duration_sec: float = 3600.0) -> float:
    """Remaining effective variance time in minutes with smooth interpolation.

    For 1h windows (``duration_sec <= 3605``), matches ``EFF_TAU_BY_MIN[m]`` at every
    integer minute ``t_rel_sec = 60 * m``; for multi-hour windows (e.g. 4h = 14400s),
    uses remaining minutes directly and transitions smoothly into intra-hour decay
    during the final 60 minutes.
    """
    if duration_sec > 3605.0:
        tau_sec = max(0.0, duration_sec - max(0.0, t_rel_sec))
        if tau_sec <= 0.0:
            return 0.0
        if tau_sec <= 3600.0:
            return eff_tau_min(3600.0 - tau_sec, duration_sec=3600.0)
        return tau_sec / 60.0
    if t_rel_sec <= 0.0:
        return EFF_TAU_BY_MIN[0]
    if t_rel_sec >= 3600.0:
        return 0.0
    m_f = t_rel_sec / 60.0
    m0 = int(m_f)
    if m0 >= 60:
        return 0.0
    frac = m_f - m0
    return max(0.0, EFF_TAU_BY_MIN[m0] - frac * MIN_VAR_RATIO_BY_MIN[m0])


def effective_taker_ask(ask: float, theta: float) -> float:
    """All-in Polymarket taker cost: ``ask + theta * ask * (1 - ask)``."""
    if ask <= 0.0:
        return 0.0
    return min(0.999, ask + theta * ask * (1.0 - ask))


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _round_up_tick(price: float, tick: float = _TICK) -> float:
    return round(math.ceil(price / tick - 1e-9) * tick, 4)


def _z_standardize(val: float, key: str) -> float:
    mu, sd = PRE_OPEN_MR_STATS[key]
    return _clamp((val - mu) / sd, -3.0, 3.0)


# ---------------------------------------------------------------------------
# 1. Closed1mBar & HarMr1hTracker
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Closed1mBar:
    """One strictly closed 1-minute Binance spot OHLCV + taker-buy bar."""

    open_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    taker_buy_base: float = 0.0
    quote_volume: float = 0.0

    @property
    def close_ms(self) -> int:
        return self.open_ms + MS_PER_MIN

    @property
    def open_ns(self) -> int:
        return self.open_ms * NS_PER_MS

    @property
    def close_ns(self) -> int:
        return (self.open_ms + MS_PER_MIN) * NS_PER_MS


@dataclass(frozen=True, slots=True)
class HarMrFairValue:
    """Detailed output of one HAR-Parkinson + Merton + Pre-Open MR valuation."""

    p_up: float
    sigma_1m_bps: float
    eff_tau_min: float
    z_raw: float
    mr_comp: float
    z_adj: float
    log_ret_bps: float
    utc_hour: int


class HarMr1hTracker:
    """Strictly causal rolling 1m bar + spot tracker shared across BTC 1h windows."""

    def __init__(self, maxlen: int = 1500) -> None:
        if maxlen < 60:
            raise ValueError("maxlen must be >= 60")
        self._maxlen = int(maxlen)
        self._bars: deque[Closed1mBar] = deque()
        self._bar_by_open_ms: dict[int, Closed1mBar] = {}
        # Maps exact 1h window_start_ms -> exact candle open price
        self._hour_opens: dict[int, float] = {}
        self._exact_hour_opens: set[int] = set()

        # Forming 1m bar from live spot ticks (never used in causal features until closed)
        self._forming_open_ms: int | None = None
        self._forming_open: float = 0.0
        self._forming_high: float = 0.0
        self._forming_low: float = 0.0
        self._forming_close: float = 0.0
        self._forming_vol: float = 0.0
        self._forming_tbuy: float = 0.0
        self._forming_clean_open: bool = False

        self.last_spot_price: float | None = None
        self.last_spot_ts_ns: int = 0

        self._version: int = 0
        self._mr_cache: dict[tuple[int, int], float] = {}

    @property
    def bar_count(self) -> int:
        return len(self._bars)

    @property
    def bars(self) -> tuple[Closed1mBar, ...]:
        return tuple(self._bars)

    def _record_hour_open(self, open_ms: int, open_px: float, *, exact: bool) -> None:
        if open_ms % MS_PER_HOUR != 0 or not math.isfinite(open_px) or open_px <= 0.0:
            return
        if exact:
            self._hour_opens[open_ms] = open_px
            self._exact_hour_opens.add(open_ms)
        elif open_ms not in self._hour_opens:
            self._hour_opens[open_ms] = open_px
        # Bound map to most recent 48 hours
        if len(self._hour_opens) > 48:
            oldest = sorted(self._hour_opens)[:-48]
            for k in oldest:
                self._hour_opens.pop(k, None)
                self._exact_hour_opens.discard(k)

    def _append_closed_bar(self, bar: Closed1mBar, *, exact_open: bool = True) -> None:
        existing = self._bar_by_open_ms.get(bar.open_ms)
        if existing is not None:
            # Replace existing bar in place (e.g., REST bar replacing tick-formed bar)
            self._bar_by_open_ms[bar.open_ms] = bar
            rebuilt = sorted(self._bar_by_open_ms.values(), key=lambda b: b.open_ms)
            if len(rebuilt) > self._maxlen:
                for dropped in rebuilt[: len(rebuilt) - self._maxlen]:
                    self._bar_by_open_ms.pop(dropped.open_ms, None)
                rebuilt = rebuilt[-self._maxlen :]
            self._bars = deque(rebuilt)
        elif not self._bars or bar.open_ms > self._bars[-1].open_ms:
            self._bars.append(bar)
            self._bar_by_open_ms[bar.open_ms] = bar
            while len(self._bars) > self._maxlen:
                evicted = self._bars.popleft()
                self._bar_by_open_ms.pop(evicted.open_ms, None)
        else:
            # Out-of-order historical bar insertion
            self._bar_by_open_ms[bar.open_ms] = bar
            rebuilt = sorted(self._bar_by_open_ms.values(), key=lambda b: b.open_ms)
            if len(rebuilt) > self._maxlen:
                for dropped in rebuilt[: len(rebuilt) - self._maxlen]:
                    self._bar_by_open_ms.pop(dropped.open_ms, None)
                rebuilt = rebuilt[-self._maxlen :]
            self._bars = deque(rebuilt)

        if bar.open_ms % MS_PER_HOUR == 0:
            self._record_hour_open(bar.open_ms, bar.open, exact=exact_open)
        self._version += 1

    def seed_closed_1m_bars(
        self,
        bars: Sequence[Closed1mBar],
        *,
        now_ns: int | None = None,
    ) -> int:
        """Seed strictly closed 1m bars (e.g. from Binance REST warmup).

        Any bar with ``close_ns > now_ns`` is dropped when ``now_ns`` is provided.
        REST bars supersede tick-synthesized bars at the same ``open_ms`` and anchor
        exact 1h candle opens (``open_ms % 3_600_000 == 0``).
        """
        if not bars:
            return 0
        now_ms = (now_ns // NS_PER_MS) if now_ns is not None else None
        merged: dict[int, Closed1mBar] = dict(self._bar_by_open_ms)
        seeded = 0
        for bar in bars:
            if bar.open_ms % MS_PER_MIN != 0:
                continue
            if now_ms is not None and bar.close_ms > now_ms:
                continue
            if not (
                math.isfinite(bar.open)
                and math.isfinite(bar.high)
                and math.isfinite(bar.low)
                and math.isfinite(bar.close)
                and bar.open > 0.0
                and bar.high > 0.0
                and bar.low > 0.0
                and bar.close > 0.0
                and bar.low <= bar.high + 1e-12
            ):
                continue
            merged[bar.open_ms] = bar
            if bar.open_ms % MS_PER_HOUR == 0:
                self._record_hour_open(bar.open_ms, bar.open, exact=True)
            seeded += 1

        if seeded == 0:
            return 0

        ordered = sorted(merged.values(), key=lambda b: b.open_ms)
        if len(ordered) > self._maxlen:
            ordered = ordered[-self._maxlen :]
        self._bars = deque(ordered)
        self._bar_by_open_ms = {b.open_ms: b for b in ordered}

        # Clear forming bar if REST seed already closed that minute
        if self._forming_open_ms is not None and self._bars:
            if self._forming_open_ms <= self._bars[-1].open_ms:
                self._forming_open_ms = None
                self._forming_clean_open = False

        self._version += 1
        self._mr_cache.clear()
        return seeded

    def on_spot_tick(
        self,
        price: float,
        ts_ns: int,
        volume: float = 0.0,
        taker_buy_base: float = 0.0,
    ) -> Closed1mBar | None:
        """Ingest one live spot tick; closes the forming 1m bar strictly on minute rollover."""
        if not math.isfinite(price) or price <= 0.0 or ts_ns <= 0:
            return None

        vol = max(0.0, volume) if math.isfinite(volume) else 0.0
        tbuy = max(0.0, taker_buy_base) if math.isfinite(taker_buy_base) else 0.0

        if ts_ns >= self.last_spot_ts_ns:
            self.last_spot_price = float(price)
            self.last_spot_ts_ns = int(ts_ns)

        ts_ms = ts_ns // NS_PER_MS
        bar_open_ms = (ts_ms // MS_PER_MIN) * MS_PER_MIN
        is_clean_open = (ts_ms - bar_open_ms) <= _CLEAN_OPEN_MAX_LAG_MS

        # Do not regress into an already-closed bar
        if self._bars and bar_open_ms <= self._bars[-1].open_ms:
            return None

        closed: Closed1mBar | None = None
        if self._forming_open_ms is None:
            self._forming_open_ms = bar_open_ms
            self._forming_open = price
            self._forming_high = price
            self._forming_low = price
            self._forming_close = price
            self._forming_vol = vol
            self._forming_tbuy = tbuy
            self._forming_clean_open = is_clean_open
            if bar_open_ms % MS_PER_HOUR == 0 and is_clean_open:
                self._record_hour_open(bar_open_ms, price, exact=False)
            return None

        if bar_open_ms < self._forming_open_ms:
            return None

        if bar_open_ms == self._forming_open_ms:
            if price > self._forming_high:
                self._forming_high = price
            if price < self._forming_low:
                self._forming_low = price
            self._forming_close = price
            self._forming_vol += vol
            self._forming_tbuy += tbuy
            return None

        # Strict minute rollover: ts_min > cur_min -> finalize previous forming bar
        closed = Closed1mBar(
            open_ms=self._forming_open_ms,
            open=self._forming_open,
            high=self._forming_high,
            low=self._forming_low,
            close=self._forming_close,
            volume=self._forming_vol,
            taker_buy_base=self._forming_tbuy,
        )
        self._append_closed_bar(closed, exact_open=self._forming_clean_open)

        # Start new forming bar
        self._forming_open_ms = bar_open_ms
        self._forming_open = price
        self._forming_high = price
        self._forming_low = price
        self._forming_close = price
        self._forming_vol = vol
        self._forming_tbuy = tbuy
        self._forming_clean_open = is_clean_open
        if bar_open_ms % MS_PER_HOUR == 0 and is_clean_open:
            self._record_hour_open(bar_open_ms, price, exact=False)
        return closed

    def get_hour_open(self, window_start_ns: int) -> float | None:
        """Return exact 1h candle open at ``open_time_ms == window_start_ms``, or ``None``.

        Never fabricates a mid-window anchor and never uses a 60s TWAP.
        """
        window_start_ms = window_start_ns // NS_PER_MS
        bar = self._bar_by_open_ms.get(window_start_ms)
        if bar is not None:
            return bar.open
        if (
            self._forming_open_ms == window_start_ms
            and self._forming_clean_open
            and self._forming_open > 0.0
        ):
            return self._forming_open
        return self._hour_opens.get(window_start_ms)

    def _causal_bars(self, cutoff_ns: int) -> list[Closed1mBar]:
        if not self._bars:
            return []
        if self._bars[-1].close_ns <= cutoff_ns:
            return list(self._bars)
        return [b for b in self._bars if b.close_ns <= cutoff_ns]

    @staticmethod
    def _compute_lr2_and_pk(bars: Sequence[Closed1mBar]) -> tuple[list[float], list[float]]:
        n = len(bars)
        lr2: list[float] = []
        pk_var: list[float] = []
        for idx in range(n):
            b = bars[idx]
            ln_hl = math.log(max(b.high, 1e-12) / max(b.low, 1e-12))
            pk_var.append((ln_hl * ln_hl) / _LN2_4)
            if idx > 0:
                prev = bars[idx - 1]
                lr = math.log(b.close / prev.close)
                dt_min = max(1, (b.open_ms - prev.open_ms) // MS_PER_MIN)
                lr2.append((lr * lr) / float(dt_min))
        return lr2, pk_var

    @staticmethod
    def _tail_rms(vals: Sequence[float], window: int) -> float:
        if not vals:
            return 1e-6
        sl = vals[-window:] if len(vals) >= window else vals
        mean_v = sum(sl) / float(len(sl))
        return math.sqrt(max(mean_v, 1e-12))

    def estimate_sigma_1m_bps(
        self,
        ts_ns: int,
        *,
        utc_hour: int | None = None,
        min_sigma_1m_bps: float = 2.0,
        max_sigma_1m_bps: float = 65.0,
        default_sigma_1m_bps: float = 6.0,
        use_rv60_vol_floor: bool = False,
        dvol_1m_bps: float | None = None,
        dvol_vol_weight: float = 0.0,
    ) -> float:
        """Estimate strictly causal HAR-Parkinson (+ optional RV60 floor & DVOL blend) 1m vol."""
        bars = self._causal_bars(ts_ns)
        if len(bars) < 5:
            return _clamp(default_sigma_1m_bps, min_sigma_1m_bps, max_sigma_1m_bps)

        lr2, pk_var = self._compute_lr2_and_pk(bars)
        if not lr2:
            return _clamp(default_sigma_1m_bps, min_sigma_1m_bps, max_sigma_1m_bps)

        rv_15m = self._tail_rms(lr2, 15)
        rv_60m = self._tail_rms(lr2, 60)
        rv_240m = self._tail_rms(lr2, 240)
        rv_1440m = self._tail_rms(lr2, 1440)

        pk_60m = self._tail_rms(pk_var, 60)
        pk_240m = self._tail_rms(pk_var, 240)

        # Guard purely flat synthetic/1-tick-per-minute bars where H == L on every bar
        if pk_60m <= 1.0001e-6 and rv_60m > 1e-5:
            pk_60m = max(1e-6, _PK60_TO_RV60_FALLBACK * rv_60m)
        if pk_240m <= 1.0001e-6 and rv_240m > 1e-5:
            pk_240m = max(1e-6, _PK240_TO_RV240_FALLBACK * rv_240m)

        hr = ((ts_ns // NS_PER_SEC) // 3600) % 24 if utc_hour is None else (utc_hour % 24)
        hr_mult = UTC_HOUR_VOL_MULT[hr]

        w = HAR_MERTON_WEIGHTS
        log_sig = (
            w[0]
            + w[1] * math.log(rv_15m)
            + w[2] * math.log(rv_60m)
            + w[3] * math.log(rv_240m)
            + w[4] * math.log(rv_1440m)
            + w[5] * math.log(pk_60m)
            + w[6] * math.log(pk_240m)
            + w[7] * math.log(hr_mult)
        )
        sigma_bps = math.exp(log_sig) * 1e4
        if not math.isfinite(sigma_bps):
            return _clamp(default_sigma_1m_bps, min_sigma_1m_bps, max_sigma_1m_bps)
        if use_rv60_vol_floor:
            sigma_bps = max(sigma_bps, rv_60m * 1e4)
        if dvol_vol_weight > 0.0 and dvol_1m_bps is not None and dvol_1m_bps > 0.5:
            dw = _clamp(dvol_vol_weight, 0.0, 0.90)
            sigma_bps = math.exp(
                (1.0 - dw) * math.log(max(sigma_bps, 0.5)) + dw * math.log(dvol_1m_bps)
            )
        return _clamp(sigma_bps, min_sigma_1m_bps, max_sigma_1m_bps)

    def _lookup_bar_at_or_before(
        self,
        target_open_ms: int,
        max_tol_ms: int = 120_000,
    ) -> Closed1mBar | None:
        bar = self._bar_by_open_ms.get(target_open_ms)
        if bar is not None:
            return bar
        # Check tiny backward tolerance (1..2 minutes) for sparse live streams
        for step in range(MS_PER_MIN, max_tol_ms + 1, MS_PER_MIN):
            cand = self._bar_by_open_ms.get(target_open_ms - step)
            if cand is not None:
                return cand
        return None

    def compute_pre_open_mr(self, window_start_ns: int) -> float:
        """Compute strictly lagged Pre-Open MR composite using ONLY bars ending <= window_start_ns.

        Uses ``c[i-1]`` (zero overlap with ``o[i]``). Gracefully defaults missing
        volume/OFI (or warm-up horizons) to neutral ``0.0`` z-score.
        """
        window_start_ms = window_start_ns // NS_PER_MS
        cache_key = (window_start_ms, self._version)
        cached = self._mr_cache.get(cache_key)
        if cached is not None:
            return cached

        pre_bars = self._causal_bars(window_start_ns)
        if len(pre_bars) < 2:
            return 0.0

        lr2, _ = self._compute_lr2_and_pk(pre_bars)
        if not lr2:
            return 0.0
        sig_pre = self._tail_rms(lr2, 240)

        b_m1 = self._lookup_bar_at_or_before(window_start_ms - 1 * MS_PER_MIN)
        b_m16 = self._lookup_bar_at_or_before(window_start_ms - 16 * MS_PER_MIN)
        b_m61 = self._lookup_bar_at_or_before(window_start_ms - 61 * MS_PER_MIN)
        b_m241 = self._lookup_bar_at_or_before(window_start_ms - 241 * MS_PER_MIN)

        has_any = False

        z_0_15 = 0.0
        if b_m1 is not None and b_m16 is not None:
            r_0_15 = _clamp(
                math.log(b_m1.close / b_m16.close) / (sig_pre * math.sqrt(15.0)),
                -3.5,
                3.5,
            )
            z_0_15 = _z_standardize(r_0_15, "r_0_15")
            has_any = True

        z_15_60 = 0.0
        if b_m16 is not None and b_m61 is not None:
            r_15_60 = _clamp(
                math.log(b_m16.close / b_m61.close) / (sig_pre * math.sqrt(45.0)),
                -3.5,
                3.5,
            )
            z_15_60 = _z_standardize(r_15_60, "r_15_60")
            has_any = True

        z_60_240 = 0.0
        if b_m61 is not None and b_m241 is not None:
            r_60_240 = _clamp(
                math.log(b_m61.close / b_m241.close) / (sig_pre * math.sqrt(180.0)),
                -3.5,
                3.5,
            )
            z_60_240 = _z_standardize(r_60_240, "r_60_240")
            has_any = True

        # Pre-open 1h spot OFI: strictly bars [window_start - 60m, window_start - 1m]
        ofi_start_ms = window_start_ms - 60 * MS_PER_MIN
        ofi_end_ms = window_start_ms - MS_PER_MIN
        vol_sum = 0.0
        tbuy_sum = 0.0
        for b in pre_bars:
            if ofi_start_ms <= b.open_ms <= ofi_end_ms:
                vol_sum += b.volume
                tbuy_sum += b.taker_buy_base

        z_ofi_1h = 0.0
        if vol_sum > 1e-9:
            ofi_val = (tbuy_sum / vol_sum) - 0.5
            z_ofi_1h = _z_standardize(ofi_val, "ofi_1h")
            has_any = True

        if not has_any:
            return 0.0

        mr_raw = (
            PRE_OPEN_MR_WEIGHTS["r_0_15"] * z_0_15
            + PRE_OPEN_MR_WEIGHTS["r_15_60"] * z_15_60
            + PRE_OPEN_MR_WEIGHTS["r_60_240"] * z_60_240
            + PRE_OPEN_MR_WEIGHTS["ofi_1h"] * z_ofi_1h
        )
        mr_comp = _z_standardize(mr_raw, "mr_comp")

        # Keep cache bounded
        if len(self._mr_cache) > 64:
            self._mr_cache.clear()
        self._mr_cache[cache_key] = mr_comp
        return mr_comp

    def fair_value(
        self,
        *,
        spot_price: float,
        spot_open: float,
        ts_ns: int,
        window_start_ns: int,
        window_end_ns: int,
        min_sigma_1m_bps: float = 2.0,
        max_sigma_1m_bps: float = 65.0,
        default_sigma_1m_bps: float = 6.0,
        beta_mr: float = -0.0681,
        merton_q_jump: float = 0.0535,
        merton_s_jump: float = 2.231,
        use_rv60_vol_floor: bool = False,
        dvol_1m_bps: float | None = None,
        dvol_vol_weight: float = 0.0,
        use_student_t_cdf: bool = False,
    ) -> HarMrFairValue:
        """Compute HAR-Parkinson (+ DVOL / Student-t12) + Pre-Open MR fair P(Up)."""
        utc_hour = ((window_start_ns // NS_PER_SEC) // 3600) % 24
        duration_sec = max(60.0, (window_end_ns - window_start_ns) / 1e9)
        t_rel_sec = max(0.0, (ts_ns - window_start_ns) / 1e9)
        tau_sec = max(0.0, (window_end_ns - ts_ns) / 1e9)
        log_ret = math.log(spot_price / spot_open)
        log_ret_bps = log_ret * 1e4

        sigma_bps = self.estimate_sigma_1m_bps(
            ts_ns,
            utc_hour=utc_hour,
            min_sigma_1m_bps=min_sigma_1m_bps,
            max_sigma_1m_bps=max_sigma_1m_bps,
            default_sigma_1m_bps=default_sigma_1m_bps,
            use_rv60_vol_floor=use_rv60_vol_floor,
            dvol_1m_bps=dvol_1m_bps,
            dvol_vol_weight=dvol_vol_weight,
        )
        mr_comp = self.compute_pre_open_mr(window_start_ns)

        if tau_sec <= 0.0:
            p_up = 1.0 if spot_price >= spot_open else 0.0
            return HarMrFairValue(
                p_up=p_up,
                sigma_1m_bps=sigma_bps,
                eff_tau_min=0.0,
                z_raw=0.0,
                mr_comp=mr_comp,
                z_adj=0.0,
                log_ret_bps=log_ret_bps,
                utc_hour=utc_hour,
            )

        etau = max(1e-6, eff_tau_min(t_rel_sec, duration_sec=duration_sec))
        sigma_1m = sigma_bps * 1e-4
        z_raw = log_ret / (sigma_1m * math.sqrt(etau))
        z_adj = z_raw + beta_mr * mr_comp * math.sqrt(min(60.0, etau) / 60.0)
        raw_p = (
            student_t_cdf_df12(z_adj)
            if use_student_t_cdf
            else merton_cdf(z_adj, q_jump=merton_q_jump, s_jump=merton_s_jump)
        )
        p_up = _clamp(raw_p, 0.0, 1.0)
        return HarMrFairValue(
            p_up=p_up,
            sigma_1m_bps=sigma_bps,
            eff_tau_min=etau,
            z_raw=z_raw,
            mr_comp=mr_comp,
            z_adj=z_adj,
            log_ret_bps=log_ret_bps,
            utc_hour=utc_hour,
        )

    def fair_prob_up(
        self,
        *,
        spot_price: float,
        spot_open: float,
        ts_ns: int,
        window_start_ns: int,
        window_end_ns: int,
        min_sigma_1m_bps: float = 2.0,
        max_sigma_1m_bps: float = 65.0,
        default_sigma_1m_bps: float = 6.0,
        beta_mr: float = -0.0681,
        merton_q_jump: float = 0.0535,
        merton_s_jump: float = 2.231,
    ) -> float:
        """Convenience wrapper returning scalar fair probability ``P(Up)``."""
        return self.fair_value(
            spot_price=spot_price,
            spot_open=spot_open,
            ts_ns=ts_ns,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            min_sigma_1m_bps=min_sigma_1m_bps,
            max_sigma_1m_bps=max_sigma_1m_bps,
            default_sigma_1m_bps=default_sigma_1m_bps,
            beta_mr=beta_mr,
            merton_q_jump=merton_q_jump,
            merton_s_jump=merton_s_jump,
        ).p_up


# ---------------------------------------------------------------------------
# 2. Btc1hHarMrParams
# ---------------------------------------------------------------------------


class Btc1hHarMrParams(BaseModel):
    """Strict Pydantic v2 parameters for the BTC 1h HAR-Merton + Pre-Open MR engine."""

    model_config = ConfigDict(extra="forbid")

    interval_mins: int = Field(default=60, gt=0)
    trend_distance_v2: bool = False
    entry_start_sec: float = Field(default=1440.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=120.0, ge=0.0)
    early_p_min: float = Field(default=0.65, ge=0.01, le=0.99)
    late_p_min: float = Field(default=0.65, ge=0.01, le=0.99)
    ramp_end_sec: float = Field(default=2700.0, ge=0.0)
    entry_min_price: float = Field(default=0.01, ge=0.01, le=0.99)
    entry_max_price: float = Field(default=0.95, ge=0.01, le=0.99)
    min_taker_ev: float = Field(default=0.020, ge=0.0, le=0.50)
    max_book_spread: float = Field(default=0.03, gt=0.0, le=1.0)
    reject_complement_desync: bool = True
    skip_utc_hours: tuple[int, ...] = (0, 8, 16)
    skip_settlement_utc_hours: tuple[int, ...] = ()
    max_entries_per_window: int = Field(default=1, ge=1)
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)
    taker_slip_cap: float = Field(default=0.02, ge=0.0, le=0.20)
    taker_fee_theta: float = Field(default=0.01, ge=0.0, le=1.0)
    sl_enabled: bool = False
    tp_lock_enabled: bool = False
    tp_max_opp_price: float = Field(default=0.01, ge=0.0, le=0.50)
    tp_min_lock_profit: float = Field(default=0.05, ge=0.0, le=1.0)
    tp_min_tau_sec: float = Field(default=120.0, ge=0.0)
    spot_max_stale_sec: float = Field(default=5.0, gt=0.0)
    fail_open_pure_poly: bool = True
    fail_open_entry_start_sec: float = Field(default=1440.0, ge=0.0)
    fail_open_min_price: float = Field(default=0.78, ge=0.01, le=0.99)
    fail_open_max_price: float = Field(default=0.94, ge=0.01, le=0.99)
    fail_open_min_lead_hold_sec: float = Field(default=30.0, ge=0.0)
    fail_open_max_window_lead_flips: int = Field(default=1, ge=0)
    default_sigma_1m_bps: float = Field(default=6.0, gt=0.0)
    min_sigma_1m_bps: float = Field(default=2.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=65.0, gt=0.0)
    beta_mr: float = Field(default=-0.0681)
    merton_q_jump: float = Field(default=0.0535, ge=0.0, le=0.50)
    merton_s_jump: float = Field(default=2.231, gt=1.0)
    min_merge_shares: float = Field(default=1.0, gt=0.0)
    # P0/P1 multi-signal vol calibration, veto filters & odds/Kelly sizing (opt-in)
    use_rv60_vol_floor: bool = False
    dvol_vol_weight: float = Field(default=0.0, ge=0.0, le=0.90)
    use_student_t_cdf: bool = False
    max_iv_rv_ratio: float = Field(default=0.0, ge=0.0, le=10.0)
    max_ret_5m_exhaustion_bps: float = Field(default=0.0, ge=0.0, le=500.0)
    max_perp_ofi_15m_chase: float = Field(default=0.0, ge=0.0, le=0.50)
    min_book_obi: float = Field(default=-1.0, ge=-1.0, le=1.0)
    odds_aware_sizing: bool = False
    kelly_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    kelly_ref_risk_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    ref_entry_price: float = Field(default=0.78, gt=0.01, le=0.99)
    min_order_shares: float = Field(default=5.0, gt=0.0)
    intel_stale_ttl_sec: float = Field(default=300.0, ge=30.0, le=3600.0)

    @model_validator(mode="after")
    def _validate(self) -> Btc1hHarMrParams:
        if self.trend_distance_v2 and (
            self.interval_mins != 60 or self.order_size != 5 or self.max_net_shares != 5
            or self.max_entries_per_window != 1 or self.sl_enabled or self.tp_lock_enabled
            or self.kelly_fraction or self.odds_aware_sizing
        ):
            raise ValueError("Trend Distance V2 requires a single fixed five-share 1h entry")
        if (
            self.entry_min_price > self.entry_max_price
            or self.early_p_min > self.entry_max_price
            or self.late_p_min > self.entry_max_price
            or self.order_size > self.max_net_shares
            or self.min_sigma_1m_bps > self.max_sigma_1m_bps
            or self.fail_open_min_price > self.fail_open_max_price
        ):
            raise ValueError("Invalid price band, sizing, or volatility bounds")
        for hr in self.skip_utc_hours:
            if not (0 <= hr <= 23):
                raise ValueError(f"Invalid UTC hour in skip_utc_hours: {hr}")
        for hr in self.skip_settlement_utc_hours:
            if not (0 <= hr <= 23):
                raise ValueError(f"Invalid UTC hour in skip_settlement_utc_hours: {hr}")
        return self

    def dynamic_p_min(self, t_rel_sec: float) -> float:
        """Linear probability floor ramp from ``early_p_min`` to ``late_p_min``."""
        if self.early_p_min == self.late_p_min or self.ramp_end_sec <= self.entry_start_sec:
            return self.early_p_min
        if t_rel_sec <= self.entry_start_sec:
            return self.early_p_min
        if t_rel_sec >= self.ramp_end_sec:
            return self.late_p_min
        frac = (t_rel_sec - self.entry_start_sec) / (self.ramp_end_sec - self.entry_start_sec)
        return self.early_p_min + frac * (self.late_p_min - self.early_p_min)


# ---------------------------------------------------------------------------
# 3. Btc1hHarMrStateMachine (100% Buy-Only, Zero Micro-Cancels)
# ---------------------------------------------------------------------------


class Btc1hHarMrStateMachine:
    """100% Buy-Only, zero-micro-cancel BTC 1h HAR-Merton + Pre-Open MR state machine.

    Matches the exact state-machine interface expected by ``BuyOnlyFavoriteMMStrategy``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: Btc1hHarMrParams,
        tracker: HarMr1hTracker | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self.tracker = tracker if tracker is not None else HarMr1hTracker()

        self.effective_order_size: float = params.order_size
        self.effective_max_net_shares: float = params.max_net_shares
        self.sizing_frozen: bool = False
        self.sizing_decision: Any = None
        self._intel: MarketIntelSnapshot | None = None
        self.distance_anchor: float | None = None
        self._distance_ticks: deque[tuple[int, float]] = deque()
        self._distance_slot = -1
        self._distance_consumed = False
        self._distance_l1: tuple[float, ...] | None = None
        self._distance_change_ns = 0

        self.spot_open: float | None = self.tracker.get_hour_open(window_start_ns)
        self.active_order: _sm.ActiveOrder | None = None
        self._pcid: str | None = None
        self._pending_taker_id: str | None = None
        self._pending_taker_ts_ns: int = 0
        self._pending_taker_intent: _sm.OrderIntent | None = None

        self.phase: _sm.WindowPhase = _sm.WindowPhase.IDLE
        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.total_fees: float = 0.0
        self.flips: int = 0
        self.sl_exits: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0

        self.entries_count: int = 0
        self._entry_cids: set[str] = set()

        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self._last_fv: HarMrFairValue | None = None
        self._last_pricing_mode: str = "uninitialized"

        self._now: int = 0
        self.last_merge_req_ns: int = 0
        self.total_lead_flips: int = 0
        self._lead_side: _sm.Outcome | None = None
        self._hold_side: _sm.Outcome | None = None
        self._hold_since_ns: int = 0

        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

    # ---- Properties matching BuyOnlyFavoriteMMStrategy contract ----

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.window_end_ns - self.window_start_ns) / 1e9)

    @property
    def effective_clip_shares(self) -> float:
        return self.effective_order_size

    @property
    def net_shares(self) -> float:
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.up_shares - self.dn_shares)

    @property
    def matched_shares(self) -> float:
        return min(self.up_shares, self.dn_shares)

    @property
    def dominant_side(self) -> _sm.Outcome | None:
        if self.net_shares > _DUST:
            return "Up"
        if self.net_shares < -_DUST:
            return "Down"
        return None

    @property
    def opposite_side(self) -> _sm.Outcome | None:
        dom = self.dominant_side
        if dom is None:
            return None
        return "Down" if dom == "Up" else "Up"

    @property
    def dominant_vwap(self) -> float:
        dom = self.dominant_side
        if dom == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if dom == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return 0.0

    # ---- Sizing & inventory helpers ----

    def open_inventory_value_usdc(self) -> float:
        m = self.matched_shares
        u = (self.up_shares - m) * self.up_cost / self.up_shares if self.up_shares > 1e-9 else 0.0
        d = (self.dn_shares - m) * self.dn_cost / self.dn_shares if self.dn_shares > 1e-9 else 0.0
        return m + max(0.0, u) + max(0.0, d)

    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        busy = self.sizing_frozen or self.active_order or self.maker_fills or self.taker_fills
        if order_size <= 0.0 or busy or max(self.up_shares, self.dn_shares) > 1e-9:
            return False
        self.effective_order_size = float(order_size)
        self.effective_max_net_shares = max(
            self.effective_order_size,
            float(max_net) if max_net is not None else self.effective_max_net_shares,
        )
        return True

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        ok = self.set_dynamic_order_size(decision.clip_shares, decision.max_net_shares)
        if ok:
            self.sizing_decision = decision
        return ok

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str) -> None:
        if self._pcid == client_order_id:
            self._pcid = None

    # ---- Internal helpers ----

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _is_taker_inflight(self, ts_ns: int) -> bool:
        return bool(
            self._pending_taker_id is not None
            and ts_ns - self._pending_taker_ts_ns < _TAKER_INFLIGHT_NS
        )

    def _cancel(self, reason: str) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None or self._pcid == ao.client_order_id:
            return []
        self._pcid = ao.client_order_id
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1
        return [_sm.CancelOrder(client_order_id=ao.client_order_id, reason=reason)]

    def _block(
        self,
        reason: str,
        acts: list[_sm.Action],
        phase: _sm.WindowPhase = _sm.WindowPhase.IDLE,
    ) -> list[_sm.Action]:
        self.phase = phase
        self._record_blocked(reason)
        return acts + self._cancel(reason)

    @staticmethod
    def _bid_peg(book: _sm.BookTop) -> float | None:
        tk = min(
            math.floor(book.bid / _TICK + 1e-9),
            math.floor((book.ask - _TICK) / _TICK + 1e-9),
        )
        return round(tk * _TICK, 4) if (book.bid > 0.0 and book.ask > _TICK and tk >= 1) else None

    def _refresh_exact_spot_open(self) -> None:
        exact = self.tracker.get_hour_open(self.window_start_ns)
        if exact is not None and exact > 0.0:
            # Prefer exact Binance 1m bar open at open_ms == window_start_ms
            if self.spot_open is None or (
                (self.window_start_ns // NS_PER_MS) in self.tracker._exact_hour_opens
            ):
                self.spot_open = exact

    def _update_book_stats(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> float | None:
        u_ok = 0.0 < book_up.bid < book_up.ask < 1.0
        d_ok = 0.0 < book_dn.bid < book_dn.ask < 1.0
        if not (u_ok or d_ok):
            return None
        mid_up = (
            0.25 * (book_up.bid + book_up.ask + 2.0 - book_dn.bid - book_dn.ask)
            if (u_ok and d_ok)
            else (
                0.5 * (book_up.bid + book_up.ask)
                if u_ok
                else 1.0 - 0.5 * (book_dn.bid + book_dn.ask)
            )
        )
        self.last_mid_up = mid_up

        # Track Pure-Poly fail-open lead hold & lead flips
        fav_now: _sm.Outcome = "Up" if mid_up >= 0.50 else "Down"
        fav_book = book_up if fav_now == "Up" else book_dn
        if (
            fav_book.ask >= self.params.fail_open_min_price - 1e-9
            and fav_book.bid > 0.50
        ):
            if self._hold_side != fav_now or self._hold_since_ns == 0:
                self._hold_side = fav_now
                self._hold_since_ns = ts_ns
        else:
            self._hold_side = None
            self._hold_since_ns = 0

        lead_sig: _sm.Outcome | None = (
            "Up"
            if mid_up >= 0.50 + _LEAD_FLIP_DB
            else ("Down" if mid_up <= 0.50 - _LEAD_FLIP_DB else None)
        )
        if lead_sig is not None:
            if self._lead_side is not None and lead_sig != self._lead_side:
                self.total_lead_flips += 1
            self._lead_side = lead_sig

        return mid_up

    def _reconcile_tp_maker(
        self,
        outcome: _sm.Outcome,
        price: float,
        size: float,
    ) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None:
            return [
                _sm.PlaceMakerBid(
                    outcome=outcome,
                    price=price,
                    size=size,
                    intent=_sm.OrderIntent.TP_LOCK,
                )
            ]
        if self._pcid == ao.client_order_id:
            return []
        if ao.outcome != outcome or ao.intent != _sm.OrderIntent.TP_LOCK:
            return self._cancel("intent_change")
        if abs(size - ao.size) >= _DUST:
            return self._cancel("hedge_resize")
        if abs(price - ao.price) > _TICK + 1e-9:
            return self._cancel("requote")
        return []

    # ---- Spot & Timer hooks ----

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Set 1h candle-open anchor without allowing mid-window restarts to overwrite it."""
        self._refresh_exact_spot_open()
        if self.spot_open is not None:
            return
        if not clean:
            # Never anchor a dirty mid-window spot price; wait for exact 1m bar or fail-open
            return
        if math.isfinite(spot_open) and spot_open > 0.0:
            self.spot_open = float(spot_open)

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach the latest immutable ``MarketIntelSnapshot`` (non-blocking)."""
        self._intel = snap

    def _intel_and_obi_veto(
        self,
        side: _sm.Outcome,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> str | None:
        p = self.params
        if p.min_book_obi > -0.999:
            obi = book_obi_net(book_up, book_dn, side)
            if obi is not None and obi < p.min_book_obi - 1e-9:
                return "book_obi_adverse"
        snap = self._intel
        if snap is None:
            return None
        ttl = p.intel_stale_ttl_sec
        sign = 1.0 if side == "Up" else -1.0
        if (
            p.max_iv_rv_ratio > 0.0
            and snap.is_dvol_fresh(ts_ns, ttl)
            and snap.iv_rv60_ratio is not None
            and snap.iv_rv60_ratio > p.max_iv_rv_ratio + 1e-9
        ):
            return "iv_rv_spike"
        if snap.is_binance_fresh(ts_ns, ttl):
            if (
                p.max_ret_5m_exhaustion_bps > 0.0
                and snap.btc_ret_5m_bps is not None
                and sign * snap.btc_ret_5m_bps > p.max_ret_5m_exhaustion_bps + 1e-9
            ):
                return "ret_5m_exhaustion"
            if (
                p.max_perp_ofi_15m_chase > 0.0
                and snap.perp_ofi_15m is not None
                and sign * snap.perp_ofi_15m > p.max_perp_ofi_15m_chase + 1e-9
            ):
                return "perp_ofi_chase"
        return None

    def on_spot_tick(
        self,
        price: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
        *,
        volume: float = 0.0,
        taker_buy_base: float = 0.0,
    ) -> list[_sm.Action]:
        """Update tracker on live spot tick. ALWAYS returns ``[]`` (zero micro-cancels)."""
        _ = (book_up, book_dn)
        if self.params.trend_distance_v2 and math.isfinite(price) and price > 0:
            ticks = self._distance_ticks
            if not ticks or ts_ns >= ticks[-1][0]:
                ticks.append((ts_ns, price))
                while ticks and ts_ns - ticks[0][0] > 6 * NS_PER_SEC:
                    ticks.popleft()
        self.tracker.on_spot_tick(price, ts_ns, volume=volume, taker_buy_base=taker_buy_base)
        self._refresh_exact_spot_open()
        return []

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        self._now = ts_ns = max(ts_ns, self._now)
        matched = self.matched_shares
        min_m = max(1e-9, self.params.min_merge_shares)
        poll = (
            self.pending_merge_shares > 0.0
            and ts_ns - self.last_merge_req_ns >= _MERGE_POLL_NS
        )
        if matched < min_m or (matched - self.pending_merge_shares < min_m and not poll):
            return None
        self.pending_merge_shares = matched
        self.last_merge_req_ns = ts_ns
        self.merge_requests += 1
        return _sm.RequestMerge(condition_id=self.condition_id, matched_shares=matched)

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau = (self.window_end_ns - ts_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return acts + self._cancel("window_expired")
        if (
            tau <= self.params.entry_cutoff_sec
            and self.active_order is not None
            and self.active_order.intent == _sm.OrderIntent.BUILD
        ):
            return self._block("entry_cutoff", acts)
        return acts

    # ---- Core Book Update (100% Buy-Only Capped-FAK Taker) ----

    def record_l1_change(self, ts_ns: int, up: _sm.BookTop, dn: _sm.BookTop) -> None:
        if self.params.trend_distance_v2:
            l1 = (
                up.bid, up.ask, up.bid_size, up.ask_size, dn.bid, dn.ask, dn.bid_size, dn.ask_size,
            )
            if l1 != self._distance_l1:
                self._distance_change_ns, self._distance_l1 = ts_ns, l1

    def _distance_entry(
        self, ts_ns: int, up: _sm.BookTop, dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """BTC hourly distance control from scripts/trend_frequency, one signal per window."""
        p = self.params
        self.record_l1_change(ts_ns, up, dn)
        t = (ts_ns - self.window_start_ns) // NS_PER_SEC
        if (
            self._distance_consumed or t % 10 != 5 or t <= self._distance_slot
            or not p.entry_start_sec <= t < 3600 - p.entry_cutoff_sec
            or self.entries_count or self.up_shares or self.dn_shares
            or self._pending_taker_id or self.active_order is not None
        ):
            return []
        self._distance_slot = t
        snap = self._intel
        anchor = self.distance_anchor
        if anchor is None or not math.isfinite(anchor) or anchor <= 0:
            return self._block("distance_missing_open", [])
        if (
            snap is None or not snap.is_binance_fresh(ts_ns) or not snap.is_dvol_fresh(ts_ns)
            or max(snap.binance_ts_ns, snap.dvol_ts_ns) > ts_ns
        ):
            return self._block("distance_stale_intel", [])
        rv, dv = snap.spot_rv_60m_bps, snap.dvol_1m_bps
        ret, flow = snap.btc_ret_5m_bps, snap.perp_ofi_5m
        if (
            rv is None or dv is None or ret is None or flow is None
            or not all(math.isfinite(x) for x in (rv, dv, ret, flow))
            or rv <= 0 or dv <= 0
        ):
            return self._block("distance_missing_intel", [])
        cutoff = self.window_start_ns + (t - 1) * NS_PER_SEC
        oldest = ts_ns - p.spot_max_stale_sec * NS_PER_SEC
        spot = next(
            (px for stamp, px in reversed(self._distance_ticks) if oldest <= stamp <= cutoff),
            None,
        )
        if spot is None:
            return self._block("distance_stale_spot", [])
        sign = 1 if spot > anchor else -1
        book = up if sign > 0 else dn
        if (
            not 0 <= ts_ns - self._distance_change_ns <= 5 * NS_PER_SEC
            or not 0 < book.bid < book.ask or not book.ask_size >= 5
            or not p.entry_min_price <= book.ask <= p.entry_max_price
            or book.ask - book.bid > p.max_book_spread + 1e-9
            or not 0.999999 <= up.ask + dn.ask <= 1.030001
        ):
            return self._block("distance_book", [])
        if abs(ret) > 45 or sign * flow > 0.22:
            return self._block("distance_exhaustion", [])
        sigma = max(2.0, 0.75 * rv + 0.25 * dv)
        z = abs(1e4 * math.log(spot / anchor)) / (sigma * math.sqrt(60 - t / 60))
        fair = 0.5 + 0.5 * math.erf(z / math.sqrt(2))
        self.last_p_twap_bs_up = fair if sign > 0 else 1 - fair
        self._last_pricing_mode = "trend_distance_v2"
        cap = min(p.entry_max_price, round(book.ask + p.taker_slip_cap, 4))
        if z < 1.5 or fair < cap + p.taker_fee_theta * cap * (1 - cap):
            return self._block("distance_margin", [])
        self._distance_consumed = True
        self.phase = _sm.WindowPhase.BUILDING
        return [_sm.PlaceTakerBuy(
            outcome="Up" if sign > 0 else "Down", shares=p.order_size,
            max_price=cap, intent=_sm.OrderIntent.BUILD,
        )]

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
    ) -> list[_sm.Action]:
        """Evaluate Polymarket L1 book + HAR-Merton + Pre-Open MR fair value."""
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if tau <= 0.0:
            self.phase = _sm.WindowPhase.EXPIRED
            return acts + self._cancel("window_expired")

        mid_up = self._update_book_stats(ts_ns, book_up, book_dn)
        if self.params.trend_distance_v2:
            return acts + self._distance_entry(ts_ns, book_up, book_dn)
        self._refresh_exact_spot_open()
        p = self.params

        # Optional TP_LOCK on existing inventory (disabled by default; strictly Buy-Opposite Maker)
        dom, opp, qty = self.dominant_side, self.opposite_side, self.abs_net
        vwap, ao = self.dominant_vwap, self.active_order
        if dom is not None and opp is not None:
            if p.tp_lock_enabled and tau >= p.tp_min_tau_sec - 1e-9:
                opp_book = book_dn if opp == "Down" else book_up
                peg = self._bid_peg(opp_book)
                self.last_best_bid_peg = peg
                if (
                    peg is not None
                    and peg <= min(p.tp_max_opp_price, 1.0 - vwap - p.tp_min_lock_profit) + 1e-9
                ):
                    self.phase = _sm.WindowPhase.TP_LOCKING
                    return acts + self._reconcile_tp_maker(opp, peg, qty)
            if ao is not None and ao.intent == _sm.OrderIntent.TP_LOCK:
                return acts + self._cancel("hedge_condition_cleared")
        elif ao is not None and ao.intent == _sm.OrderIntent.TP_LOCK:
            return acts + self._cancel("hedge_condition_cleared")

        # Entry gates
        utc_hour = ((self.window_start_ns // NS_PER_SEC) // 3600) % 24
        if utc_hour in p.skip_utc_hours:
            return self._block("skip_utc_hour", acts)
        if p.skip_settlement_utc_hours:
            end_utc_hour = ((self.window_end_ns // NS_PER_SEC) // 3600) % 24
            if end_utc_hour in p.skip_settlement_utc_hours:
                return self._block("skip_settlement_hour", acts)

        if self.entries_count >= p.max_entries_per_window:
            self._record_blocked("max_entries")
            return acts

        rem = self.effective_max_net_shares - qty
        if rem < _DUST:
            self._record_blocked("max_inventory")
            return acts

        if tau <= p.entry_cutoff_sec + 1e-9:
            return self._block("entry_cutoff", acts)

        if t_rel < p.entry_start_sec - 1e-9:
            return self._block("pre_open", acts)

        if (
            mid_up is None
            or not (0.0 < book_up.bid < book_up.ask < 1.0)
            or not (0.0 < book_dn.bid < book_dn.ask < 1.0)
        ):
            return self._block("invalid_book", acts)

        if self._is_taker_inflight(ts_ns):
            return acts

        if (
            p.reject_complement_desync
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            self._record_blocked("complement_desync")
            return acts

        # Spot freshness & anchor check
        spot_px = self.tracker.last_spot_price
        spot_ts = self.tracker.last_spot_ts_ns
        spot_fresh = (
            spot_px is not None
            and spot_px > 0.0
            and spot_ts > 0
            and (ts_ns - spot_ts) / 1e9 <= p.spot_max_stale_sec + 1e-9
        )
        has_anchor = self.spot_open is not None and self.spot_open > 0.0

        sz = min(self.effective_order_size, rem)
        if sz < _DUST:
            return acts

        # Branch A: Primary HAR-Parkinson + DVOL/Student-t12 + Pre-Open MR Capped-FAK Taker
        if spot_fresh and has_anchor:
            assert spot_px is not None and self.spot_open is not None
            live_dvol_1m = (
                self._intel.dvol_1m_bps
                if (
                    self._intel is not None
                    and p.dvol_vol_weight > 0.0
                    and self._intel.is_dvol_fresh(ts_ns, p.intel_stale_ttl_sec)
                )
                else None
            )
            fv = self.tracker.fair_value(
                spot_price=spot_px,
                spot_open=self.spot_open,
                ts_ns=ts_ns,
                window_start_ns=self.window_start_ns,
                window_end_ns=self.window_end_ns,
                min_sigma_1m_bps=p.min_sigma_1m_bps,
                max_sigma_1m_bps=p.max_sigma_1m_bps,
                default_sigma_1m_bps=p.default_sigma_1m_bps,
                beta_mr=p.beta_mr,
                merton_q_jump=p.merton_q_jump,
                merton_s_jump=p.merton_s_jump,
                use_rv60_vol_floor=p.use_rv60_vol_floor,
                dvol_1m_bps=live_dvol_1m,
                dvol_vol_weight=p.dvol_vol_weight,
                use_student_t_cdf=p.use_student_t_cdf,
            )
            self._last_fv = fv
            self.last_p_twap_bs_up = fv.p_up
            self._last_pricing_mode = "har_mr"
            p_min_now = p.dynamic_p_min(t_rel)

            best_side: _sm.Outcome | None = None
            best_ask: float = 0.0
            best_p_side: float = 0.0
            best_ev: float = -1.0
            best_eff_ask: float = 0.0
            wide_cnt = 0
            band_fail_cnt = 0
            ev_fail_cnt = 0

            for side, sb, p_side in (
                ("Up", book_up, fv.p_up),
                ("Down", book_dn, 1.0 - fv.p_up),
            ):
                if sb.ask - sb.bid > p.max_book_spread + 1e-9:
                    wide_cnt += 1
                    continue
                if (
                    p_side < p_min_now - 1e-9
                    or sb.ask < p.entry_min_price - 1e-9
                    or sb.ask > p.entry_max_price + 1e-9
                    or sb.ask >= 0.99
                    or sb.ask < _TICK - 1e-9
                ):
                    band_fail_cnt += 1
                    continue
                eff_ask = effective_taker_ask(sb.ask, p.taker_fee_theta)
                ev = p_side - eff_ask
                if ev < p.min_taker_ev - 1e-9:
                    ev_fail_cnt += 1
                    continue
                if ev > best_ev:
                    best_ev = ev
                    best_side = side  # type: ignore[assignment]
                    best_ask = sb.ask
                    best_p_side = p_side
                    best_eff_ask = eff_ask

            if best_side is None:
                if wide_cnt == 2:
                    self._record_blocked("wide_spread")
                elif ev_fail_cnt > 0:
                    self._record_blocked("insufficient_ev")
                elif band_fail_cnt > 0:
                    self._record_blocked("price_out_of_band")
                else:
                    self._record_blocked("wide_spread")
                return acts

            veto_reason = self._intel_and_obi_veto(best_side, ts_ns, book_up, book_dn)
            if veto_reason is not None:
                self._record_blocked(veto_reason)
                return acts

            raw_cap = min(0.99, p.entry_max_price, _round_up_tick(best_ask + p.taker_slip_cap))
            ev_cap = best_ask
            max_steps = max(0, int(round((raw_cap - best_ask) / _TICK)))
            for step in range(1, max_steps + 1):
                cand = round(best_ask + step * _TICK, 4)
                if cand > raw_cap + 1e-9:
                    break
                if (
                    effective_taker_ask(cand, p.taker_fee_theta)
                    <= best_p_side - p.min_taker_ev + 1e-9
                ):
                    ev_cap = cand
                else:
                    break
            cap_px = min(raw_cap, ev_cap)
            order_sz = (
                odds_and_kelly_shares(
                    base_shares=sz,
                    min_shares=p.min_order_shares,
                    actual_ask=best_ask,
                    ref_entry_price=p.ref_entry_price,
                    ev=best_ev,
                    eff_ask=best_eff_ask,
                    kelly_fraction=p.kelly_fraction,
                    kelly_ref_risk_pct=p.kelly_ref_risk_pct,
                    odds_aware=p.odds_aware_sizing,
                )
                if (p.odds_aware_sizing or p.kelly_fraction > 0.0)
                else sz
            )
            self.phase = _sm.WindowPhase.BUILDING
            return acts + [
                _sm.PlaceTakerBuy(
                    outcome=best_side,
                    shares=order_sz,
                    max_price=cap_px,
                    intent=_sm.OrderIntent.BUILD,
                )
            ]

        # Branch B: Fail-open Pure-Poly 1h Capped-FAK Taker fallback
        if not p.fail_open_pure_poly:
            reason = "spot_open_missing" if not has_anchor else "spot_stale"
            return self._block(reason, acts)

        self._last_pricing_mode = "pure_poly_fallback"
        if t_rel < p.fail_open_entry_start_sec - 1e-9:
            self._record_blocked("fail_open_pre_open")
            return acts

        if self.total_lead_flips > p.fail_open_max_window_lead_flips:
            self._record_blocked("max_lead_flips")
            return acts

        side = "Up" if mid_up >= 0.50 else "Down"
        sb = book_up if side == "Up" else book_dn
        if sb.ask - sb.bid > p.max_book_spread + 1e-9:
            self._record_blocked("wide_spread")
            return acts

        if not (p.fail_open_min_price - 1e-9 <= sb.ask <= p.fail_open_max_price + 1e-9):
            self._record_blocked("price_out_of_band")
            return acts

        held = (
            (ts_ns - self._hold_since_ns) / 1e9
            if (self._hold_side == side and self._hold_since_ns > 0)
            else 0.0
        )
        if held < p.fail_open_min_lead_hold_sec - 1e-9:
            self._record_blocked("lead_hold_short")
            return acts

        cap_px = min(0.99, p.fail_open_max_price, _round_up_tick(sb.ask + p.taker_slip_cap))
        self.phase = _sm.WindowPhase.BUILDING
        return acts + [
            _sm.PlaceTakerBuy(
                outcome=side,
                shares=sz,
                max_price=cap_px,
                intent=_sm.OrderIntent.BUILD,
            )
        ]

    # ---- Order lifecycle & fills ----

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        self.active_order = _sm.ActiveOrder(client_order_id, outcome, price, size, intent, ts_ns)
        if self._pcid == client_order_id:
            self._pcid = None

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        if self.active_order is not None and self.active_order.client_order_id == client_order_id:
            self.active_order.accepted_ns = self.active_order.accepted_ns or ts_ns

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = shares
        self._now = max(ts_ns, self._now)
        self._pending_taker_id = client_order_id
        self._pending_taker_ts_ns = self._now
        self._pending_taker_intent = intent

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            self.active_order = None
        if client_order_id in (None, self._pcid):
            self._pcid = None
        if client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None
            self._pending_taker_intent = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = (reason, intent)
        if ts_ns > 0:
            self._now = max(ts_ns, self._now)
        self.on_order_canceled(client_order_id)

    def on_fill(
        self,
        outcome: _sm.Outcome,
        qty: float,
        price: float,
        is_taker: bool,
        ts_ns: int,
        fee: float = 0.0,
        client_order_id: str | None = None,
        intent: _sm.OrderIntent | None = None,
        order_closed: bool = True,
    ) -> None:
        if qty <= 0.0:
            return
        self._now = ts_ns = max(ts_ns, self._now)
        prev_dom = self.dominant_side

        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price

        self.sizing_frozen = True
        self.total_fees += max(0.0, fee)
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1

        eff_intent = intent
        if eff_intent is None:
            if (
                self.active_order is not None
                and client_order_id in (None, self.active_order.client_order_id)
            ):
                eff_intent = self.active_order.intent
            elif client_order_id is not None and client_order_id == self._pending_taker_id:
                eff_intent = self._pending_taker_intent

        is_build_fill = eff_intent == _sm.OrderIntent.BUILD or (
            eff_intent is None and (prev_dom is None or outcome == prev_dom)
        )
        if is_build_fill:
            if client_order_id is not None:
                if client_order_id not in self._entry_cids:
                    self._entry_cids.add(client_order_id)
                    self.entries_count += 1
            else:
                self.entries_count += 1

        if self.active_order is not None and client_order_id in (
            None,
            self.active_order.client_order_id,
        ):
            rem_ao = self.active_order.size - qty
            if rem_ao <= max(1e-6, _DUST * 0.1):
                self.active_order = None
                self._pcid = None
            else:
                self.active_order.size = rem_ao

        if (client_order_id == self._pending_taker_id) if client_order_id else is_taker:
            if order_closed:
                self._pending_taker_id = None
                self._pending_taker_intent = None

        if prev_dom is not None and outcome != prev_dom and self.abs_net <= _DUST:
            if eff_intent == _sm.OrderIntent.TP_LOCK or self.phase == _sm.WindowPhase.TP_LOCKING:
                self.tp_cycles += 1
            self.phase = _sm.WindowPhase.IDLE

    def on_merge_complete(self, merged_shares: float) -> None:
        m = min(max(0.0, merged_shares), self.up_shares, self.dn_shares)
        if m <= 0.0:
            return
        for leg in ("up", "dn"):
            sh = getattr(self, f"{leg}_shares")
            cost = getattr(self, f"{leg}_cost")
            rem = 0.0 if sh - m <= 1e-9 else sh - m
            setattr(self, f"{leg}_shares", rem)
            setattr(self, f"{leg}_cost", 0.0 if rem == 0.0 else max(0.0, cost - m * cost / sh))
        self.merged_shares += m
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - m)

    on_merge_confirmed = on_merge_complete

    # ---- Telemetry ----

    def pricing_snapshot(self) -> dict[str, Any]:
        fv = self._last_fv
        peg = self.last_best_bid_peg
        mid = self.last_mid_up
        spot_age = (
            round(max(0.0, (self._now - self.tracker.last_spot_ts_ns) / 1e9), 3)
            if (self._now > 0 and self.tracker.last_spot_ts_ns > 0)
            else None
        )
        return {
            "spot_twap_open": self.spot_open,
            "sigma_1m_bps": None if fv is None else round(fv.sigma_1m_bps, 4),
            "p_twap_bs_up": None if fv is None else round(fv.p_up, 4),
            "p_model_up": None if fv is None else round(fv.p_up, 4),
            "delta_cents_per_bp": None,
            "eff_tau_min": None if fv is None else round(fv.eff_tau_min, 4),
            "z_raw": None if fv is None else round(fv.z_raw, 4),
            "mr_comp": None if fv is None else round(fv.mr_comp, 4),
            "z_adj": None if fv is None else round(fv.z_adj, 4),
            "spot_price": self.tracker.last_spot_price,
            "spot_age_sec": spot_age,
            "pricing_mode": self._last_pricing_mode,
            "best_bid_peg": None if peg is None else round(peg, 4),
            "flips": self.flips,
            "mid_up": None if mid is None else round(mid, 4),
            "tp_cycles": self.tp_cycles,
            "entries_count": self.entries_count,
            "total_lead_flips": self.total_lead_flips,
            "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_order_size,
            "effective_max_net_shares": self.effective_max_net_shares,
            "sizing_reason": getattr(self.sizing_decision, "reason", None),
        }

    def get_metrics(self) -> dict[str, Any]:
        keys = (
            "condition_id",
            "up_shares",
            "dn_shares",
            "up_cost",
            "dn_cost",
            "net_shares",
            "matched_shares",
            "merged_shares",
            "dominant_side",
            "dominant_vwap",
            "flips",
            "sl_exits",
            "tp_cycles",
            "maker_fills",
            "taker_fills",
            "merge_requests",
            "total_fees",
            "entries_count",
            "total_lead_flips",
            "spot_open",
            "last_mid_up",
            "last_best_bid_peg",
            "last_p_twap_bs_up",
        )
        return {k: getattr(self, k) for k in keys} | {
            "phase": self.phase.value,
            "pricing_mode": self._last_pricing_mode,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }


# ---------------------------------------------------------------------------
# 4. Fail-Safe Binance 1m Kline REST Warmup Helpers (1-2 calls for 1,500 bars)
# ---------------------------------------------------------------------------


def _normalize_binance_symbol(symbol: str) -> str:
    clean = symbol.strip().upper().replace("-", "").replace("/", "")
    if clean.endswith(("USDT", "USDC", "FDUSD")):
        return clean
    return f"{clean}USDT"


def parse_binance_1m_klines(
    raw_klines: Sequence[Sequence[Any]],
    *,
    now_ms: int,
) -> list[Closed1mBar]:
    """Parse Binance ``/api/v3/klines`` 1m JSON rows into strictly closed ``Closed1mBar``s.

    Strictly drops any forming/future candle (``close_ms > now_ms`` or
    ``raw_close_ms >= now_ms``) to guarantee zero lookahead.
    """
    bars: list[Closed1mBar] = []
    for row in raw_klines:
        if len(row) < 6:
            continue
        try:
            open_ms = int(row[0])
            open_px = float(row[1])
            high_px = float(row[2])
            low_px = float(row[3])
            close_px = float(row[4])
            vol = float(row[5])
            raw_close_ms = int(row[6]) if len(row) > 6 else (open_ms + MS_PER_MIN - 1)
            qvol = float(row[7]) if len(row) > 7 else 0.0
            tbuy = float(row[9]) if len(row) > 9 else 0.0
        except (TypeError, ValueError):
            continue

        close_ms = open_ms + MS_PER_MIN
        if close_ms > now_ms or raw_close_ms >= now_ms:
            continue
        if open_ms % MS_PER_MIN != 0:
            continue
        if not (
            math.isfinite(open_px)
            and math.isfinite(high_px)
            and math.isfinite(low_px)
            and math.isfinite(close_px)
            and open_px > 0.0
            and high_px > 0.0
            and low_px > 0.0
            and close_px > 0.0
            and low_px <= min(open_px, close_px) + 1e-12
            and high_px >= max(open_px, close_px) - 1e-12
        ):
            continue

        bars.append(
            Closed1mBar(
                open_ms=open_ms,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=max(0.0, vol) if math.isfinite(vol) else 0.0,
                taker_buy_base=max(0.0, tbuy) if math.isfinite(tbuy) else 0.0,
                quote_volume=max(0.0, qvol) if math.isfinite(qvol) else 0.0,
            )
        )

    bars.sort(key=lambda b: b.open_ms)
    deduped: list[Closed1mBar] = []
    last_open = -1
    for b in bars:
        if b.open_ms > last_open:
            deduped.append(b)
            last_open = b.open_ms
    return deduped


def fetch_binance_1m_klines(
    symbol: str = "BTCUSDT",
    limit: int = 1500,
    *,
    timeout_sec: float = 5.0,
    proxy_url: str | None = None,
    now_ms: int | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> list[Closed1mBar]:
    """Synchronously fetch up to ``limit`` closed 1m Binance klines (1-2 REST calls).

    Never raises; returns ``[]`` cleanly on network/HTTP errors so startup never crashes.
    """
    rest_symbol = _normalize_binance_symbol(symbol)
    target = max(1, min(3000, int(limit)))
    eff_now_ms = now_ms if now_ms is not None else int(time.time() * 1000)

    raw_rows: list[Sequence[Any]] = []
    try:
        with httpx.Client(proxy=proxy_url, timeout=timeout_sec) as client:
            end_time_ms: int | None = None
            remaining = target + 2  # +2 buffer for the still-forming candle
            while remaining > 0:
                batch_lim = min(1000, remaining)
                params: dict[str, Any] = {
                    "symbol": rest_symbol,
                    "interval": "1m",
                    "limit": batch_lim,
                }
                if end_time_ms is not None:
                    params["endTime"] = end_time_ms

                payload: list[Any] | None = None
                for base in base_urls:
                    url = f"{base.rstrip('/')}/api/v3/klines"
                    try:
                        resp = client.get(url, params=params)
                        if resp.status_code != 200:
                            continue
                        data = resp.json()
                        if isinstance(data, list):
                            payload = data
                            break
                    except Exception:
                        continue

                if not payload:
                    break
                raw_rows.extend(payload)
                remaining -= len(payload)
                if len(payload) < batch_lim:
                    break
                try:
                    earliest_open = int(payload[0][0])
                except (TypeError, ValueError, IndexError):
                    break
                end_time_ms = earliest_open - 1
    except Exception:
        return []

    parsed = parse_binance_1m_klines(raw_rows, now_ms=eff_now_ms)
    return parsed[-target:] if len(parsed) > target else parsed


async def fetch_binance_1m_klines_async(
    symbol: str = "BTCUSDT",
    limit: int = 1500,
    *,
    timeout_sec: float = 5.0,
    proxy_url: str | None = None,
    now_ms: int | None = None,
    base_urls: Sequence[str] = DEFAULT_BINANCE_REST_BASES,
) -> list[Closed1mBar]:
    """Asynchronously fetch up to ``limit`` closed 1m Binance klines (1-2 REST calls).

    Never raises; returns ``[]`` cleanly on network/HTTP errors so startup never crashes.
    """
    rest_symbol = _normalize_binance_symbol(symbol)
    target = max(1, min(3000, int(limit)))
    eff_now_ms = now_ms if now_ms is not None else int(time.time() * 1000)

    raw_rows: list[Sequence[Any]] = []
    try:
        async with httpx.AsyncClient(proxy=proxy_url, timeout=timeout_sec) as client:
            end_time_ms: int | None = None
            remaining = target + 2
            while remaining > 0:
                batch_lim = min(1000, remaining)
                params: dict[str, Any] = {
                    "symbol": rest_symbol,
                    "interval": "1m",
                    "limit": batch_lim,
                }
                if end_time_ms is not None:
                    params["endTime"] = end_time_ms

                payload: list[Any] | None = None
                for base in base_urls:
                    url = f"{base.rstrip('/')}/api/v3/klines"
                    try:
                        resp = await client.get(url, params=params)
                        if resp.status_code != 200:
                            continue
                        data = resp.json()
                        if isinstance(data, list):
                            payload = data
                            break
                    except Exception:
                        continue

                if not payload:
                    break
                raw_rows.extend(payload)
                remaining -= len(payload)
                if len(payload) < batch_lim:
                    break
                try:
                    earliest_open = int(payload[0][0])
                except (TypeError, ValueError, IndexError):
                    break
                end_time_ms = earliest_open - 1
    except Exception:
        return []

    parsed = parse_binance_1m_klines(raw_rows, now_ms=eff_now_ms)
    return parsed[-target:] if len(parsed) > target else parsed


__all__ = [
    "DEFAULT_BINANCE_REST_BASES",
    "EFF_TAU_BY_MIN",
    "HAR_MERTON_WEIGHTS",
    "MIN_VAR_RATIO_BY_MIN",
    "PRE_OPEN_MR_STATS",
    "PRE_OPEN_MR_WEIGHTS",
    "UTC_HOUR_VOL_MULT",
    "Btc1hHarMrParams",
    "Btc1hHarMrStateMachine",
    "Closed1mBar",
    "HarMr1hTracker",
    "HarMrFairValue",
    "eff_tau_min",
    "effective_taker_ask",
    "fetch_binance_1m_klines",
    "fetch_binance_1m_klines_async",
    "merton_cdf",
    "norm_cdf",
    "parse_binance_1m_klines",
]
