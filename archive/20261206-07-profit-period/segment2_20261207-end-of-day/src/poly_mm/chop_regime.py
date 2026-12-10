"""Causal Rolling Volatility & Reversal Regime Monitor ("ChopRegimeMonitor").

Computes strictly causal rolling volatility and reversal-rate indicators from
closed 1-minute BTC OHLC bars (seeded at startup from Binance REST ``1m`` klines
and updated continuously from live spot ticks):

- ``wick_ratio``: ``sum(high - low) / sum(|close - open|)`` over the last N
  closed 1m bars. Empirically the #1 causal predictor of intra-window 5m
  reversals across 211,108 BTC 5m windows (IS + OOS).
- ``wick_frac``: ``1 - 1 / wick_ratio`` in ``[0, 1]`` (intra-bar rejection fraction).
- ``rv_1m_bps``: rolling close-to-close 1m log-return realized volatility (bp/min).
- ``parkinson_1m_bps``: rolling Parkinson range volatility (bp/min) capturing
  intra-minute wick amplitude even when close-to-close returns appear small.
- ``flip_rate_1m``: fraction of adjacent 1m candles with opposite body signs.
- ``window_rev_rate``: fraction of recent closed 5m windows whose minute-1
  direction reversed by minute-5 close.

Classifies the market into 4 mutually exclusive causal regimes for dedicated
chop-market execution:
- ``DEAD_CHOP``: ``wick_ratio >= wick_thresh`` and ``rv_1m_bps < dead_rv_max_bps``
  (low-vol high-wick dead-cat chop -> hard BUILD stand-down).
- ``WIDE_CHOP``: ``wick_ratio >= wick_thresh`` and ``rv_1m_bps >= dead_rv_max_bps``
  (high-vol wide-range chop -> disciplined pullback sniper mode).
- ``LOW_VOL_CALM``: ``wick_ratio < wick_thresh`` and ``rv_1m_bps < calm_rv_max_bps``.
- ``TREND_CLEAN``: ``wick_ratio < wick_thresh`` and ``rv_1m_bps >= calm_rv_max_bps``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from poly_mm.ma_regime import NS_PER_SEC, OHLCBar

if TYPE_CHECKING:
    from poly_mm.config import StrategyParams

ChopRegimeName = Literal[
    "UNWARMED",
    "DEAD_CHOP",
    "WIDE_CHOP",
    "LOW_VOL_CALM",
    "TREND_CLEAN",
]

_ONE_MIN_NS = 60 * NS_PER_SEC
_FIVE_MIN_NS = 300 * NS_PER_SEC
_PARKINSON_DENOM = 4.0 * math.log(2.0)


@dataclass(frozen=True, slots=True)
class ChopRegimeSnapshot:
    """Point-in-time causal volatility & reversal regime snapshot."""

    ready: bool
    regime: ChopRegimeName
    bars_used: int
    wick_ratio: float
    wick_frac: float
    rv_1m_bps: float
    parkinson_1m_bps: float
    flip_rate_1m: float
    window_rev_rate: float | None
    chop_index: float
    # Resolved chop-strategy action knobs
    pause_build: bool = False
    risk_mult: float = 1.0
    overpay_adjust: float = 0.0
    min_open_sec: float = 0.0
    min_sigma_1m_bps: float = 0.0
    block_eth_opposite: bool = False
    min_eth_rel_bps: float | None = None

    def format_heartbeat(self) -> str:
        """Compact single-token telemetry summary for live heartbeats."""
        if not self.ready:
            return f"UNWARMED(n={self.bars_used})"
        wr_str = f",wr={self.window_rev_rate:.2f}" if self.window_rev_rate is not None else ""
        return (
            f"{self.regime}(w={self.wick_ratio:.2f},rv={self.rv_1m_bps:.1f},"
            f"fl={self.flip_rate_1m:.2f}{wr_str})"
        )


class ChopRegimeMonitor:
    """Strictly causal rolling volatility & reversal monitor on closed 1m OHLC bars."""

    def __init__(
        self,
        *,
        lookback_bars: int = 30,
        min_bars: int = 10,
        max_history_bars: int = 60,
    ) -> None:
        self.lookback_bars = max(5, int(lookback_bars))
        self.min_bars = max(5, min(int(min_bars), self.lookback_bars))
        cap = max(int(max_history_bars), self.lookback_bars + 10)
        self._closed: deque[OHLCBar] = deque(maxlen=cap)
        self._open_bar_ns: int = -1
        self._cur_o: float = 0.0
        self._cur_h: float = 0.0
        self._cur_l: float = 0.0
        self._cur_c: float = 0.0
        self._last_tick_ns: int = 0
        self._cached_key: tuple[int, int] | None = None
        self._cached_stats: (
            tuple[float, float, float, float, float, float | None, float] | None
        ) = None

    @property
    def closed_bar_count(self) -> int:
        return len(self._closed)

    @property
    def warm(self) -> bool:
        return len(self._closed) >= self.min_bars

    def seed_bars(self, bars: Sequence[OHLCBar]) -> int:
        """Seed strictly closed 1m OHLC bars (chronological, deduplicated)."""
        valid = [
            b
            for b in bars
            if b.open > 0.0
            and b.high > 0.0
            and b.low > 0.0
            and b.close > 0.0
            and b.close_ns > b.open_ns
            and (b.close_ns - b.open_ns) == _ONE_MIN_NS
        ]
        if not valid:
            return 0
        valid.sort(key=lambda b: b.open_ns)
        last_open = self._closed[-1].open_ns if self._closed else -1
        added = 0
        for b in valid:
            if b.open_ns > last_open:
                self._closed.append(b)
                last_open = b.open_ns
                added += 1
        if added > 0:
            self._cached_key = None
            self._cached_stats = None
        return added

    def on_spot_tick(self, price: float, ts_ns: int) -> bool:
        """Ingest a spot price tick; returns True when a 1m bar closes causally."""
        if price <= 0.0 or not math.isfinite(price) or ts_ns <= 0:
            return False
        if ts_ns < self._last_tick_ns:
            return False
        self._last_tick_ns = ts_ns

        bucket_ns = (ts_ns // _ONE_MIN_NS) * _ONE_MIN_NS
        # Ignore ticks that belong to an already-seeded closed minute
        if self._closed and bucket_ns <= self._closed[-1].open_ns:
            return False

        closed_new = False
        if self._open_bar_ns < 0:
            self._open_bar_ns = bucket_ns
            self._cur_o = self._cur_h = self._cur_l = self._cur_c = price
            return False

        if bucket_ns > self._open_bar_ns:
            # Promote completed 1m bar to closed buffer
            bar = OHLCBar(
                open_ns=self._open_bar_ns,
                close_ns=self._open_bar_ns + _ONE_MIN_NS,
                open=self._cur_o,
                high=self._cur_h,
                low=self._cur_l,
                close=self._cur_c,
            )
            if not self._closed or bar.open_ns > self._closed[-1].open_ns:
                self._closed.append(bar)
                self._cached_key = None
                self._cached_stats = None
                closed_new = True
            self._open_bar_ns = bucket_ns
            self._cur_o = self._cur_h = self._cur_l = self._cur_c = price
            return closed_new

        # Same minute bucket: update forming bar H/L/C
        if price > self._cur_h:
            self._cur_h = price
        if price < self._cur_l:
            self._cur_l = price
        self._cur_c = price
        return False

    def _compute_stats(
        self,
    ) -> tuple[float, float, float, float, float, float | None, float]:
        n_total = len(self._closed)
        last_open = self._closed[-1].open_ns if n_total > 0 else -1
        key = (n_total, last_open)
        if self._cached_key == key and self._cached_stats is not None:
            return self._cached_stats

        recent = list(self._closed)[-self.lookback_bars :]
        n = len(recent)

        # 1. Wick ratio = sum(high - low) / sum(|close - open|)
        rng_sum = sum(max(b.high - b.low, 0.0) for b in recent)
        body_sum = sum(abs(b.close - b.open) for b in recent)
        if body_sum <= 1e-12:
            wick_ratio = 10.0 if rng_sum > 1e-12 else 1.0
        else:
            wick_ratio = max(1.0, min(10.0, rng_sum / body_sum))
        wick_frac = max(0.0, min(1.0, 1.0 - 1.0 / wick_ratio))

        # 2. Close-to-close realized volatility (bp/min)
        rets: list[float] = []
        for i in range(1, n):
            prev_c = recent[i - 1].close
            cur_c = recent[i].close
            if prev_c > 0.0 and cur_c > 0.0:
                rets.append(math.log(cur_c / prev_c))
        if len(rets) >= 2:
            mean_r = sum(rets) / len(rets)
            var_r = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
            rv_1m_bps = math.sqrt(max(var_r, 0.0)) * 1e4
        else:
            rv_1m_bps = 0.0

        # 3. Parkinson range volatility (bp/min)
        hl_sq = [
            math.log(b.high / b.low) ** 2
            for b in recent
            if b.high > 0.0 and b.low > 0.0 and b.high >= b.low
        ]
        if hl_sq:
            parkinson_1m_bps = math.sqrt((sum(hl_sq) / len(hl_sq)) / _PARKINSON_DENOM) * 1e4
        else:
            parkinson_1m_bps = rv_1m_bps

        # 4. Adjacent 1m candle sign-flip rate
        signs = [
            1 if b.close > b.open else (-1 if b.close < b.open else 0)
            for b in recent
        ]
        flips = sum(1 for i in range(1, len(signs)) if signs[i] * signs[i - 1] < 0)
        flip_rate_1m = flips / max(len(signs) - 1, 1)

        # 5. Closed 5m aligned window reversal rate (minute-1 dir vs minute-5 close)
        by_open = {b.open_ns: b for b in self._closed}
        five_min_starts = sorted(
            {
                (b.open_ns // _FIVE_MIN_NS) * _FIVE_MIN_NS
                for b in self._closed
            }
        )
        w_revs = 0
        w_tot = 0
        for w0 in five_min_starts[-12:]:
            b0 = by_open.get(w0)
            b4 = by_open.get(w0 + 4 * _ONE_MIN_NS)
            if b0 is None or b4 is None:
                continue
            # Ensure all 5 contiguous 1m bars exist
            if not all((w0 + k * _ONE_MIN_NS) in by_open for k in range(1, 4)):
                continue
            if b0.close != b0.open:
                w_tot += 1
                if (b0.close > b0.open and b4.close < b0.open) or (
                    b0.close < b0.open and b4.close > b0.open
                ):
                    w_revs += 1
        window_rev_rate = (w_revs / w_tot) if w_tot > 0 else None

        # 6. Composite standardized chop index (fixed physical anchors, zero lookahead)
        pr_ratio = parkinson_1m_bps / max(rv_1m_bps, 0.5)
        chop_index = (
            0.60 * ((wick_ratio - 1.45) / 0.25)
            + 0.25 * ((flip_rate_1m - 0.47) / 0.09)
            + 0.15 * ((pr_ratio - 0.80) / 0.20)
        )

        stats = (
            wick_ratio,
            wick_frac,
            rv_1m_bps,
            parkinson_1m_bps,
            flip_rate_1m,
            window_rev_rate,
            chop_index,
        )
        self._cached_key = key
        self._cached_stats = stats
        return stats

    def evaluate(self, params: StrategyParams) -> ChopRegimeSnapshot:
        """Evaluate current causal regime and dedicated chop-market action knobs."""
        n_bars = len(self._closed)
        if n_bars < self.min_bars:
            return ChopRegimeSnapshot(
                ready=False,
                regime="UNWARMED",
                bars_used=n_bars,
                wick_ratio=1.0,
                wick_frac=0.0,
                rv_1m_bps=0.0,
                parkinson_1m_bps=0.0,
                flip_rate_1m=0.0,
                window_rev_rate=None,
                chop_index=0.0,
                pause_build=params.chop_regime_enabled and params.chop_regime_fail_closed,
                risk_mult=1.0,
            )

        (
            wick_ratio,
            wick_frac,
            rv_1m_bps,
            parkinson_1m_bps,
            flip_rate_1m,
            window_rev_rate,
            chop_index,
        ) = self._compute_stats()

        is_chop = wick_ratio >= params.chop_wick_ratio_thresh - 1e-9
        if is_chop and rv_1m_bps < params.chop_dead_rv_max_bps:
            regime: ChopRegimeName = "DEAD_CHOP"
            if params.chop_regime_enabled:
                return ChopRegimeSnapshot(
                    ready=True,
                    regime=regime,
                    bars_used=min(n_bars, self.lookback_bars),
                    wick_ratio=wick_ratio,
                    wick_frac=wick_frac,
                    rv_1m_bps=rv_1m_bps,
                    parkinson_1m_bps=parkinson_1m_bps,
                    flip_rate_1m=flip_rate_1m,
                    window_rev_rate=window_rev_rate,
                    chop_index=chop_index,
                    pause_build=params.chop_dead_pause_build,
                    risk_mult=0.0 if params.chop_dead_pause_build else params.chop_dead_risk_mult,
                    overpay_adjust=params.chop_dead_overpay_adjust,
                    min_sigma_1m_bps=(
                        parkinson_1m_bps if params.chop_use_parkinson_vol_floor else 0.0
                    ),
                    block_eth_opposite=True,
                )
        elif is_chop:
            regime = "WIDE_CHOP"
            if params.chop_regime_enabled:
                return ChopRegimeSnapshot(
                    ready=True,
                    regime=regime,
                    bars_used=min(n_bars, self.lookback_bars),
                    wick_ratio=wick_ratio,
                    wick_frac=wick_frac,
                    rv_1m_bps=rv_1m_bps,
                    parkinson_1m_bps=parkinson_1m_bps,
                    flip_rate_1m=flip_rate_1m,
                    window_rev_rate=window_rev_rate,
                    chop_index=chop_index,
                    pause_build=False,
                    risk_mult=params.chop_wide_risk_mult,
                    overpay_adjust=params.chop_wide_overpay_adjust,
                    min_open_sec=params.chop_wide_min_open_sec,
                    min_sigma_1m_bps=(
                        parkinson_1m_bps if params.chop_use_parkinson_vol_floor else 0.0
                    ),
                    block_eth_opposite=params.chop_wide_block_eth_opposite,
                    min_eth_rel_bps=params.chop_wide_min_eth_rel_bps,
                )
        elif rv_1m_bps < params.chop_calm_rv_max_bps:
            regime = "LOW_VOL_CALM"
            if params.chop_regime_enabled:
                return ChopRegimeSnapshot(
                    ready=True,
                    regime=regime,
                    bars_used=min(n_bars, self.lookback_bars),
                    wick_ratio=wick_ratio,
                    wick_frac=wick_frac,
                    rv_1m_bps=rv_1m_bps,
                    parkinson_1m_bps=parkinson_1m_bps,
                    flip_rate_1m=flip_rate_1m,
                    window_rev_rate=window_rev_rate,
                    chop_index=chop_index,
                    pause_build=False,
                    risk_mult=params.chop_calm_risk_mult,
                    overpay_adjust=params.chop_calm_overpay_adjust,
                )
        else:
            regime = "TREND_CLEAN"

        return ChopRegimeSnapshot(
            ready=True,
            regime=regime,
            bars_used=min(n_bars, self.lookback_bars),
            wick_ratio=wick_ratio,
            wick_frac=wick_frac,
            rv_1m_bps=rv_1m_bps,
            parkinson_1m_bps=parkinson_1m_bps,
            flip_rate_1m=flip_rate_1m,
            window_rev_rate=window_rev_rate,
            chop_index=chop_index,
            pause_build=False,
            risk_mult=1.0,
        )


__all__ = [
    "ChopRegimeMonitor",
    "ChopRegimeName",
    "ChopRegimeSnapshot",
]
