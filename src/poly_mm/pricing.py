"""Pricing, fee math, tick rounding, volatility estimation, and spot shock monitoring."""

from __future__ import annotations

import math
from collections import deque
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Protocol

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_SQRT_60 = math.sqrt(60.0)


class VolEstimator(Protocol):
    """Minimal protocol shared by volatility estimators."""

    @property
    def sigma_1s(self) -> float: ...

    @property
    def sigma_1m_bps(self) -> float: ...

    def update(self, price: float, ts_ms: int) -> float: ...


def binary_fair_prob_up(
    spot: float,
    spot_open: float,
    tau_sec: float,
    sigma_1s: float,
    *,
    twap_window_sec: float = 0.0,
    locked_twap_sum: float | None = None,
    locked_twap_sec: float = 0.0,
    locked_twap_mean: float | None = None,
) -> float:
    """Black-Scholes binary option fair probability for Up (settlement >= spot_open).

    When ``twap_window_sec <= 0.0`` (default for backward compatibility), evaluates
    standard spot-at-expiry BS ``N(d2)``.

    When ``twap_window_sec > 0.0`` (e.g. ``60.0`` for Polymarket Chainlink 60s TWAP):
    - For ``tau_sec >= twap_window_sec``: reduces remaining variance time to
      ``eff_tau = max(1.0, tau_sec - (2.0 / 3.0) * twap_window_sec)``.
    - For ``0 < tau_sec < twap_window_sec``: blends already-realized final-window
      TWAP progress with current spot:
      ``expected_twap = (locked_contrib + tau_sec * spot) / twap_window_sec``
      and uses ``eff_tau = max(0.25, tau_sec**3 / (3.0 * twap_window_sec**2))``.

    Clamped to ``[0.001, 0.999]`` while ``tau_sec > 0``; exact ``1.0 / 0.5 / 0.0`` at expiry.
    """
    if spot <= 0.0 or spot_open <= 0.0:
        return 0.5

    if tau_sec <= 0.0:
        final_px = spot
        if twap_window_sec > 0.0:
            if locked_twap_mean is not None and locked_twap_mean > 0.0:
                final_px = locked_twap_mean
            elif locked_twap_sum is not None and locked_twap_sec > 0.0:
                final_px = locked_twap_sum / locked_twap_sec
        if final_px > spot_open:
            return 1.0
        if final_px < spot_open:
            return 0.0
        return 0.5

    # Standard spot-at-expiry BS
    if twap_window_sec <= 0.0:
        if sigma_1s <= 0.0:
            if spot > spot_open:
                return 0.999
            if spot < spot_open:
                return 0.001
            return 0.5

        sigma_tau = sigma_1s * math.sqrt(tau_sec)
        if sigma_tau <= 0.0:
            return 0.5

        d2 = (math.log(spot / spot_open) - 0.5 * sigma_tau * sigma_tau) / sigma_tau
        prob = 0.5 * (1.0 + math.erf(d2 / _SQRT_2))
        return max(0.001, min(0.999, prob))

    # TWAP-settled binary BS: tau_sec >= twap_window_sec
    if tau_sec >= twap_window_sec:
        if sigma_1s <= 0.0:
            if spot > spot_open:
                return 0.999
            if spot < spot_open:
                return 0.001
            return 0.5

        eff_tau = max(1.0, tau_sec - (2.0 / 3.0) * twap_window_sec)
        sigma_tau = sigma_1s * math.sqrt(eff_tau)
        if sigma_tau <= 0.0:
            return 0.5

        d2 = (math.log(spot / spot_open) - 0.5 * sigma_tau * sigma_tau) / sigma_tau
        prob = 0.5 * (1.0 + math.erf(d2 / _SQRT_2))
        return max(0.001, min(0.999, prob))

    # TWAP-settled binary BS inside the final averaging window: 0 < tau_sec < twap_window_sec
    locked_dur = max(0.0, twap_window_sec - tau_sec)
    if locked_twap_mean is not None and locked_twap_mean > 0.0:
        expected_twap = (locked_twap_mean * locked_dur + tau_sec * spot) / twap_window_sec
    elif locked_twap_sum is not None:
        if locked_twap_sec > 0.0:
            locked_mean = locked_twap_sum / locked_twap_sec
            expected_twap = (locked_mean * locked_dur + tau_sec * spot) / twap_window_sec
        else:
            expected_twap = (locked_twap_sum + tau_sec * spot) / twap_window_sec
    else:
        expected_twap = spot

    if expected_twap <= 0.0:
        return 0.5

    if sigma_1s <= 0.0:
        if expected_twap > spot_open:
            return 0.999
        if expected_twap < spot_open:
            return 0.001
        return 0.5

    eff_tau = max(0.25, (tau_sec**3) / (3.0 * (twap_window_sec**2)))
    sigma_tau = sigma_1s * math.sqrt(eff_tau)
    if sigma_tau <= 0.0:
        return 0.5

    z = math.log(expected_twap / spot_open) / sigma_tau
    prob = 0.5 * (1.0 + math.erf(z / _SQRT_2))
    return max(0.001, min(0.999, prob))


def twap_binary_fair_prob_up(
    spot: float,
    spot_open: float,
    tau_sec: float,
    sigma_1s: float,
    *,
    twap_window_sec: float = 60.0,
    locked_twap_sum: float | None = None,
    locked_twap_sec: float = 0.0,
    locked_twap_mean: float | None = None,
) -> float:
    """Convenience wrapper for 60s TWAP-adjusted Binary Black-Scholes fair probability."""
    return binary_fair_prob_up(
        spot,
        spot_open,
        tau_sec,
        sigma_1s,
        twap_window_sec=twap_window_sec,
        locked_twap_sum=locked_twap_sum,
        locked_twap_sec=locked_twap_sec,
        locked_twap_mean=locked_twap_mean,
    )


def twap_binary_delta_cents_per_bp(
    spot: float,
    spot_open: float,
    tau_sec: float,
    sigma_1s: float,
    *,
    twap_window_sec: float = 60.0,
    locked_twap_sum: float | None = None,
    locked_twap_sec: float = 0.0,
    locked_twap_mean: float | None = None,
) -> float:
    """Analytical TWAP-settled binary option Delta in cents per 1 bp spot move.

    Uses the exact same ``eff_tau`` and ``expected_spot`` blending as
    ``twap_binary_fair_prob_up``. At ATM ``d2 = 0`` with ``sigma_1m = 20 bp``:
    - ``eff_tau = 240s`` -> ``~1.00 c/bp``
    - ``eff_tau = 60s``  -> ``~2.00 c/bp``
    """
    if tau_sec <= 0.0 or spot <= 0.0 or spot_open <= 0.0 or sigma_1s <= 0.0:
        return 0.0

    if twap_window_sec <= 0.0:
        expected_spot = spot
        eff_tau = tau_sec
        weight = 1.0
    elif tau_sec >= twap_window_sec:
        expected_spot = spot
        eff_tau = max(1.0, tau_sec - (2.0 / 3.0) * twap_window_sec)
        weight = 1.0
    else:
        locked_dur = max(0.0, twap_window_sec - tau_sec)
        if locked_twap_mean is not None and locked_twap_mean > 0.0:
            expected_spot = (locked_twap_mean * locked_dur + tau_sec * spot) / twap_window_sec
        elif locked_twap_sum is not None:
            if locked_twap_sec > 0.0:
                locked_mean = locked_twap_sum / locked_twap_sec
                expected_spot = (locked_mean * locked_dur + tau_sec * spot) / twap_window_sec
            else:
                expected_spot = (locked_twap_sum + tau_sec * spot) / twap_window_sec
        else:
            expected_spot = spot
        eff_tau = max(0.25, (tau_sec**3) / (3.0 * (twap_window_sec**2)))
        weight = tau_sec / twap_window_sec

    if expected_spot <= 0.0 or eff_tau <= 0.0:
        return 0.0

    s = sigma_1s * math.sqrt(eff_tau)
    if s <= 0.0:
        return 0.0

    d2 = (math.log(expected_spot / spot_open) - 0.5 * s * s) / s
    phi = math.exp(-0.5 * d2 * d2) / _SQRT_2PI
    return (phi / (100.0 * s)) * weight


def polymarket_taker_fee(shares: float, price: float, theta: float) -> float:
    """Exact 2026 Polymarket taker fee formula: shares * theta * p * (1 - p)."""
    if shares <= 0.0 or theta <= 0.0 or price <= 0.0 or price >= 1.0:
        return 0.0
    return shares * theta * price * (1.0 - price)


def effective_taker_price(price: float, theta: float) -> float:
    """All-in per-share taker cost including Polymarket dynamic fee."""
    if price <= 0.0:
        return 0.0
    if price >= 0.999:
        return 0.999
    fee_per_share = max(0.0, theta) * price * (1.0 - price)
    return min(0.999, price + fee_per_share)


def compute_ev_capped_taker_limit(
    best_ask: float,
    fair_prob: float,
    min_ev: float,
    slip_cap: float,
    max_price: float,
    taker_fee_theta: float,
    tick: float = 0.01,
) -> float:
    """Compute EV-capped taker limit price stepping upward from ``best_ask`` by ``tick``.

    Steps from ``best_ask`` up to ``min(0.99, max_price, round_up_tick(best_ask + slip_cap))``,
    requiring every candidate step to satisfy:
    ``cand + taker_fee_theta * cand * (1 - cand) <= fair_prob - min_ev + 1e-9``.
    Returns ``0.0`` when even ``best_ask`` fails the EV or price cap constraint.
    """
    if best_ask <= 0.0 or best_ask >= 1.0 or tick <= 0.0 or max_price <= 0.0:
        return 0.0
    eff_theta = max(0.0, float(taker_fee_theta))
    raw_cap = min(0.99, max_price, round_up_tick(best_ask + max(0.0, slip_cap), tick))
    if raw_cap < best_ask - 1e-9:
        return 0.0
    ev_limit = fair_prob - min_ev + 1e-9
    if best_ask + eff_theta * best_ask * (1.0 - best_ask) > ev_limit:
        return 0.0
    ev_cap = min(raw_cap, round(best_ask, 4))
    max_steps = max(0, int(round((raw_cap - best_ask) / tick)))
    for step in range(1, max_steps + 1):
        cand = round(best_ask + step * tick, 4)
        if cand > raw_cap + 1e-9:
            break
        if cand + eff_theta * cand * (1.0 - cand) <= ev_limit:
            ev_cap = cand
        else:
            break
    return round(min(raw_cap, ev_cap), 4)


def round_down_tick(price: float, tick: float = 0.01) -> float:
    """Round price down to nearest tick increment using Decimal arithmetic."""
    d_price = Decimal(f"{price:.10f}")
    d_tick = Decimal(f"{tick:.10f}")
    ticks = (d_price / d_tick).to_integral_value(rounding=ROUND_FLOOR)
    return float(ticks * d_tick)


def round_up_tick(price: float, tick: float = 0.01) -> float:
    """Round price up to nearest tick increment using Decimal arithmetic."""
    d_price = Decimal(f"{price:.10f}")
    d_tick = Decimal(f"{tick:.10f}")
    ticks = (d_price / d_tick).to_integral_value(rounding=ROUND_CEILING)
    return float(ticks * d_tick)


class SpotTwapTracker:
    """Bounded-memory rolling time-weighted average price (TWAP) tracker.

    Coalesces high-frequency ticks into fixed ``bucket_ms`` intervals (default 200ms)
    so a 60-second rolling window retains at most ``<= 301`` tuples even at 650+ ticks/s.
    """

    def __init__(self, window_sec: float = 60.0, bucket_ms: int = 200) -> None:
        self._window_sec = max(0.0, float(window_sec))
        self._window_ms = max(1_000, int(round(self._window_sec * 1000.0)))
        self._bucket_ms = max(1, int(bucket_ms))
        self._samples: deque[tuple[int, float]] = deque()
        self._last_ts_ms: int | None = None
        self._last_price: float | None = None

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def last_price(self) -> float | None:
        return self._last_price

    @property
    def last_ts_ms(self) -> int | None:
        return self._last_ts_ms

    def update(self, price: float, ts_ms: int) -> None:
        """Ingest a causal spot price observation (O(1) amortized, strictly bounded)."""
        if price <= 0.0:
            return
        if self._last_ts_ms is not None:
            if ts_ms < self._last_ts_ms:
                return
            if ts_ms == self._last_ts_ms and price == self._last_price:
                return

        bucket = ts_ms // self._bucket_ms
        if self._samples and (self._samples[-1][0] // self._bucket_ms) == bucket:
            # Preserve bucket start timestamp while keeping latest price in bucket
            self._samples[-1] = (self._samples[-1][0], price)
        else:
            self._samples.append((ts_ms, price))

        self._last_ts_ms = ts_ms
        self._last_price = price

        cutoff_ms = ts_ms - self._window_ms
        while len(self._samples) > 1 and self._samples[1][0] <= cutoff_ms:
            self._samples.popleft()

    def interval_stats(self, start_ms: int, end_ms: int) -> tuple[float, float]:
        """Return ``(weighted_price_sec_sum, covered_sec)`` over ``[start_ms, end_ms]``.

        Strictly causal: never extrapolates past ``self._last_ts_ms`` into future intervals
        (e.g. when a future binary-option window is pre-registered 30–60 minutes early).
        """
        if not self._samples or self._last_ts_ms is None or end_ms <= start_ms:
            return (0.0, 0.0)
        if self._last_ts_ms <= start_ms:
            return (0.0, 0.0)
        eff_end_ms = min(end_ms, self._last_ts_ms)
        if eff_end_ms <= start_ms:
            return (0.0, 0.0)

        cur_p: float | None = None
        cur_t = start_ms
        weighted_sum = 0.0
        covered_ms = 0

        for s_ts, s_px in self._samples:
            if s_ts <= start_ms:
                cur_p = s_px
                continue
            if s_ts >= eff_end_ms:
                break
            if cur_p is not None:
                dt = s_ts - cur_t
                if dt > 0:
                    weighted_sum += cur_p * (dt / 1000.0)
                    covered_ms += dt
            cur_t = s_ts
            cur_p = s_px

        if cur_p is not None and eff_end_ms > cur_t:
            dt = eff_end_ms - cur_t
            weighted_sum += cur_p * (dt / 1000.0)
            covered_ms += dt

        return (weighted_sum, covered_ms / 1000.0)

    def twap(
        self,
        end_ms: int | None = None,
        window_sec: float | None = None,
    ) -> float | None:
        """Compute time-weighted average spot price over ``[end_ms - window, end_ms]``."""
        if not self._samples or self._last_ts_ms is None:
            return None

        target_end_ms = self._last_ts_ms if end_ms is None else end_ms
        if target_end_ms < self._samples[0][0]:
            return None

        win_ms = (
            self._window_ms
            if window_sec is None
            else max(1, int(round(max(0.0, window_sec) * 1000.0)))
        )
        start_ms = target_end_ms - win_ms
        if end_ms is not None and self._last_ts_ms < start_ms:
            return None
        weighted_sum, covered_sec = self.interval_stats(start_ms, target_end_ms)
        if covered_sec > 0.0:
            return weighted_sum / covered_sec

        # Single-point fallback when target_end_ms equals earliest observation
        latest: float | None = None
        for s_ts, s_px in self._samples:
            if s_ts <= target_end_ms:
                latest = s_px
            else:
                break
        return latest

    def reset(self) -> None:
        """Clear all stored observations."""
        self._samples.clear()
        self._last_ts_ms = None
        self._last_price = None


class RollingSubsampledVolEstimator:
    """Strictly causal 15s-subsampled rolling volatility estimator with market IV discount.

    Subsamples spot prices every ``sample_sec`` (default 15s), retains a bounded deque
    of log-return variance samples over ``lookback_sec`` (default 900s -> <= 60 samples),
    clamps realized volatility to ``[min_sigma_1m_bps, max_sigma_1m_bps]``, and scales by
    ``iv_scale`` (default 0.80) to match Polymarket's empirical implied-to-realized vol ratio.
    """

    def __init__(
        self,
        default_sigma_1m_bps: float = 22.0,
        lookback_sec: float = 900.0,
        sample_sec: float = 15.0,
        iv_scale: float = 0.80,
        min_sigma_1m_bps: float = 10.0,
        max_sigma_1m_bps: float = 55.0,
        fast_lookback_sec: float = 0.0,
    ) -> None:
        self._default_sigma_1s = (default_sigma_1m_bps / 10_000.0) / _SQRT_60
        self._min_sigma_1s = (min_sigma_1m_bps / 10_000.0) / _SQRT_60
        self._max_sigma_1s = (max_sigma_1m_bps / 10_000.0) / _SQRT_60
        self._lookback_ms = max(1_000, int(round(lookback_sec * 1000.0)))
        self._fast_lookback_ms = max(0, int(round(fast_lookback_sec * 1000.0)))
        self._sample_ms = max(1_000, int(round(sample_sec * 1000.0)))
        self._max_samples = max(2, int(math.ceil(lookback_sec / sample_sec)))
        self._iv_scale = iv_scale
        self._min_warmup_samples = min(4, self._max_samples)

        self._returns: deque[tuple[int, float, float]] = deque(maxlen=self._max_samples)
        self._last_sample_ts_ms: int | None = None
        self._last_sample_price: float | None = None

    @property
    def sample_count(self) -> int:
        return len(self._returns)

    @property
    def realized_sigma_1s(self) -> float:
        """Current clamped 1-second realized volatility estimate (pre-IV-discount)."""
        prior_var = self._default_sigma_1s * self._default_sigma_1s
        n = len(self._returns)
        if n == 0:
            var_1s = prior_var
        else:
            sum_r2 = 0.0
            sum_dt = 0.0
            for _, r2, dt_sec in self._returns:
                sum_r2 += r2
                sum_dt += dt_sec
            obs_var = sum_r2 / sum_dt if sum_dt > 0.0 else prior_var
            if n < self._min_warmup_samples:
                w_obs = n / float(self._min_warmup_samples)
                slow_var_1s = (1.0 - w_obs) * prior_var + w_obs * obs_var
            else:
                slow_var_1s = obs_var

            var_1s = slow_var_1s
            if self._fast_lookback_ms > 0 and n >= 4:
                fast_cutoff = self._returns[-1][0] - self._fast_lookback_ms
                fast_r2 = 0.0
                fast_dt = 0.0
                fast_n = 0
                for ts_ms, r2, dt_sec in self._returns:
                    if ts_ms >= fast_cutoff:
                        fast_r2 += r2
                        fast_dt += dt_sec
                        fast_n += 1
                if fast_n >= 4 and fast_dt > 0.0:
                    fast_var_1s = fast_r2 / fast_dt
                    var_1s = max(slow_var_1s, fast_var_1s)

        val = math.sqrt(max(var_1s, 0.0))
        if val < self._min_sigma_1s:
            return self._min_sigma_1s
        if val > self._max_sigma_1s:
            return self._max_sigma_1s
        return val

    @property
    def realized_sigma_1m_bps(self) -> float:
        """Current clamped 1-minute realized volatility in basis points."""
        return self.realized_sigma_1s * _SQRT_60 * 10_000.0

    @property
    def sigma_1s(self) -> float:
        """Effective 1-second volatility estimate (``iv_scale * realized_sigma_1s``)."""
        return self._iv_scale * self.realized_sigma_1s

    @property
    def sigma_1m_bps(self) -> float:
        """Effective 1-minute volatility estimate in basis points (for telemetry)."""
        return self.sigma_1s * _SQRT_60 * 10_000.0

    def update(self, price: float, ts_ms: int) -> float:
        """Update subsampled rolling variance with a causal spot price observation."""
        if price <= 0.0:
            return self.sigma_1s

        if self._last_sample_ts_ms is None or self._last_sample_price is None:
            self._last_sample_ts_ms = ts_ms
            self._last_sample_price = price
            return self.sigma_1s

        dt_ms = ts_ms - self._last_sample_ts_ms
        if dt_ms < self._sample_ms:
            return self.sigma_1s

        # Re-anchor cleanly across long feed gaps exceeding the lookback horizon
        if dt_ms > self._lookback_ms:
            self._returns.clear()
            self._last_sample_ts_ms = ts_ms
            self._last_sample_price = price
            return self.sigma_1s

        dt_sec = dt_ms / 1000.0
        log_ret = math.log(price / self._last_sample_price)
        self._returns.append((ts_ms, log_ret * log_ret, dt_sec))

        cutoff_ms = ts_ms - self._lookback_ms
        while len(self._returns) > 1 and self._returns[0][0] < cutoff_ms:
            self._returns.popleft()

        self._last_sample_ts_ms = ts_ms
        self._last_sample_price = price
        return self.sigma_1s

    def reset(self) -> None:
        """Reset estimator back to its cold prior."""
        self._returns.clear()
        self._last_sample_ts_ms = None
        self._last_sample_price = None


class EwmaVolEstimator:
    """Strictly causal online EWMA volatility estimator (1s-sampled log returns -> sigma_1s)."""

    def __init__(
        self,
        default_sigma_1m_bps: float = 15.0,
        alpha: float = 0.15,
        min_sigma_1s: float = 1e-5,
        max_sigma_1s: float = 5e-3,
    ) -> None:
        self._default_sigma_1s = (default_sigma_1m_bps / 10_000.0) / _SQRT_60
        self._alpha = alpha
        self._min_sigma_1s = min_sigma_1s
        self._max_sigma_1s = max_sigma_1s
        self._var_1s = self._default_sigma_1s * self._default_sigma_1s
        self._last_sample_ts_ms: int | None = None
        self._last_sample_price: float | None = None

    @property
    def sigma_1s(self) -> float:
        """Current 1-second volatility estimate (clamped)."""
        val = math.sqrt(max(self._var_1s, 0.0))
        if val < self._min_sigma_1s:
            return self._min_sigma_1s
        if val > self._max_sigma_1s:
            return self._max_sigma_1s
        return val

    @property
    def sigma_1m_bps(self) -> float:
        """Current 1-minute volatility estimate in basis points."""
        return self.sigma_1s * _SQRT_60 * 10_000.0

    def update(self, price: float, ts_ms: int) -> float:
        """Update EWMA variance with a new causal spot price observation."""
        if price <= 0.0:
            return self.sigma_1s

        if self._last_sample_ts_ms is None or self._last_sample_price is None:
            self._last_sample_ts_ms = ts_ms
            self._last_sample_price = price
            return self.sigma_1s

        dt_ms = ts_ms - self._last_sample_ts_ms
        if dt_ms < 1000:
            return self.sigma_1s

        dt_sec = dt_ms / 1000.0
        log_ret = math.log(price / self._last_sample_price)
        inst_var_1s = (log_ret * log_ret) / dt_sec
        self._var_1s = (1.0 - self._alpha) * self._var_1s + self._alpha * inst_var_1s
        self._last_sample_ts_ms = ts_ms
        self._last_sample_price = price
        return self.sigma_1s

    def reset(self) -> None:
        """Reset estimator back to its initial prior."""
        self._var_1s = self._default_sigma_1s * self._default_sigma_1s
        self._last_sample_ts_ms = None
        self._last_sample_price = None


class SpotShockMonitor:
    """O(1) amortized spot shock, open-cross, and dual-EMA chop monitor."""

    def __init__(
        self,
        window_ms: int = 5000,
        cross_deadband_bps: float = 5.0,
        ema_fast_tau_sec: float = 15.0,
        ema_slow_tau_sec: float = 60.0,
        ema_deadband_bps: float = 4.0,
        chop_flip_window_ms: int = 120_000,
        chop_min_flips: int = 4,
    ) -> None:
        self._window_ms = window_ms
        self._cross_deadband_bps = cross_deadband_bps
        self._ema_fast_tau_sec = ema_fast_tau_sec
        self._ema_slow_tau_sec = ema_slow_tau_sec
        self._ema_deadband_bps = ema_deadband_bps
        self._chop_flip_window_ms = chop_flip_window_ms
        self._chop_min_flips = chop_min_flips

        self._buf_500: deque[tuple[int, float]] = deque()
        self._buf_1500: deque[tuple[int, float]] = deque()
        self._buf_3000: deque[tuple[int, float]] = deque()

        # Bounded 1-second quote-arrival counter (60 buckets + current second -> O(1) memory)
        self._sec_counts: deque[tuple[int, int]] = deque(maxlen=60)
        self._sec_counts_sum: int = 0
        self._cur_sec: int | None = None
        self._cur_sec_count: int = 0

        # Bounded 1-second spot price history (<= 305 entries -> ret_30s_bps & ret_300s_bps)
        self._sec_prices: deque[tuple[int, float]] = deque(maxlen=305)

        self._spot_open: float | None = None
        self._open_crosses: int = 0
        self._last_open_sign: int = 0

        self._last_ts_ms: int | None = None
        self._last_ema_ts_ms: int | None = None
        self._ema_fast: float | None = None
        self._ema_slow: float | None = None
        self._last_ema_sign: int = 0
        self._ema_flip_ts_ms: deque[int] = deque()

        self._ret_500ms_bps: float = 0.0
        self._ret_1500ms_bps: float = 0.0
        self._ret_3000ms_bps: float = 0.0

    @property
    def ret_500ms_bps(self) -> float:
        """Signed spot return over the last <=500ms in basis points."""
        return self._ret_500ms_bps

    @property
    def ret_1500ms_bps(self) -> float:
        """Signed spot return over the last <=1500ms in basis points."""
        return self._ret_1500ms_bps

    @property
    def ret_3000ms_bps(self) -> float:
        """Signed spot return over the last <=3000ms in basis points."""
        return self._ret_3000ms_bps

    @property
    def activity_burst_ratio(self) -> float:
        """Recent 3-active-second quote arrival rate divided by trailing 60s baseline rate.

        Returns ``0.0`` until at least 20 distinct baseline seconds exist and the baseline
        average rate is ``>= 2.0`` ticks/sec so sparse synthetic tests never falsely trigger.
        """
        n = len(self._sec_counts)
        if n < 20:
            return 0.0
        baseline_avg = self._sec_counts_sum / float(n)
        if baseline_avg < 2.0:
            return 0.0
        last3_completed = (
            self._sec_counts[-1][1]
            + self._sec_counts[-2][1]
            + self._sec_counts[-3][1]
        ) / 3.0
        last2_plus_cur = (
            self._sec_counts[-1][1]
            + self._sec_counts[-2][1]
            + self._cur_sec_count
        ) / 3.0
        recent_rate = max(last3_completed, last2_plus_cur)
        return recent_rate / baseline_avg

    def _ret_horizon_bps(self, horizon_sec: int, min_hist_sec: int) -> float:
        if len(self._sec_prices) < 2:
            return 0.0
        cur_sec, cur_px = self._sec_prices[-1]
        oldest_sec, oldest_px = self._sec_prices[0]
        if cur_sec - oldest_sec < min_hist_sec:
            return 0.0
        target_sec = cur_sec - horizon_sec
        ref_px = oldest_px
        for s, px in reversed(self._sec_prices):
            if s <= target_sec:
                ref_px = px
                break
        if ref_px <= 0.0:
            return 0.0
        return ((cur_px - ref_px) / ref_px) * 10_000.0

    @property
    def ret_10s_bps(self) -> float:
        """Signed spot return over the last ~10s in basis points (0.0 until >= 8s history)."""
        return self._ret_horizon_bps(10, 8)

    @property
    def ret_30s_bps(self) -> float:
        """Signed spot return over the last ~30s in basis points (0.0 until >= 25s history)."""
        return self._ret_horizon_bps(30, 25)

    @property
    def ret_300s_bps(self) -> float:
        """Signed spot return over the last ~300s in basis points (0.0 until >= 240s history)."""
        return self._ret_horizon_bps(300, 240)

    @property
    def open_crosses(self) -> int:
        """Causal count of deadband-filtered sign flips around spot_open."""
        return self._open_crosses

    @property
    def ema_flips(self) -> int:
        """Count of dual-EMA crossover flips inside the chop lookback window."""
        return len(self._ema_flip_ts_ms)

    def set_spot_open(self, spot_open: float) -> None:
        """Anchor window open price and reset open-cross counter."""
        self._spot_open = spot_open
        self._open_crosses = 0
        self._last_open_sign = 0

    def update(self, mid: float, ts_ms: int, *, count_open_crosses: bool = True) -> None:
        """Ingest a new spot mid tick (strictly causal, O(1) amortized)."""
        if mid <= 0.0:
            return
        if self._last_ts_ms is not None and ts_ms < self._last_ts_ms:
            return

        # 1. Maintain 500ms / 1500ms / 3000ms horizon buffers (coalesce same-ms bursts)
        if len(self._buf_500) >= 2 and self._buf_500[-1][0] == ts_ms:
            self._buf_500[-1] = (ts_ms, mid)
        else:
            self._buf_500.append((ts_ms, mid))
        while len(self._buf_500) > 1 and ts_ms - self._buf_500[0][0] > 500:
            self._buf_500.popleft()

        if len(self._buf_1500) >= 2 and self._buf_1500[-1][0] == ts_ms:
            self._buf_1500[-1] = (ts_ms, mid)
        else:
            self._buf_1500.append((ts_ms, mid))
        while len(self._buf_1500) > 1 and ts_ms - self._buf_1500[0][0] > 1500:
            self._buf_1500.popleft()

        if len(self._buf_3000) >= 2 and self._buf_3000[-1][0] == ts_ms:
            self._buf_3000[-1] = (ts_ms, mid)
        else:
            self._buf_3000.append((ts_ms, mid))
        while len(self._buf_3000) > 1 and ts_ms - self._buf_3000[0][0] > 3000:
            self._buf_3000.popleft()

        ref_500 = self._buf_500[0][1]
        ref_1500 = self._buf_1500[0][1]
        ref_3000 = self._buf_3000[0][1]
        self._ret_500ms_bps = ((mid - ref_500) / ref_500) * 10_000.0 if ref_500 > 0.0 else 0.0
        self._ret_1500ms_bps = ((mid - ref_1500) / ref_1500) * 10_000.0 if ref_1500 > 0.0 else 0.0
        self._ret_3000ms_bps = ((mid - ref_3000) / ref_3000) * 10_000.0 if ref_3000 > 0.0 else 0.0

        # 1b. Bounded 1-second quote-arrival counter & 1s spot price history (O(1))
        sec = ts_ms // 1000
        if self._cur_sec is None:
            self._cur_sec = sec
            self._cur_sec_count = 1
        elif sec == self._cur_sec:
            self._cur_sec_count += 1
        else:
            if len(self._sec_counts) == self._sec_counts.maxlen:
                self._sec_counts_sum -= self._sec_counts[0][1]
            self._sec_counts.append((self._cur_sec, self._cur_sec_count))
            self._sec_counts_sum += self._cur_sec_count
            while self._sec_counts and sec - self._sec_counts[0][0] > 60:
                self._sec_counts_sum -= self._sec_counts.popleft()[1]
            self._cur_sec = sec
            self._cur_sec_count = 1

        if self._sec_prices and self._sec_prices[-1][0] == sec:
            self._sec_prices[-1] = (sec, mid)
        else:
            self._sec_prices.append((sec, mid))

        # 2. Causal open-cross counter with deadband (gated to post-min_open_sec by caller)
        if count_open_crosses and self._spot_open is not None and self._spot_open > 0.0:
            diff_bps = ((mid - self._spot_open) / self._spot_open) * 10_000.0
            if diff_bps >= self._cross_deadband_bps:
                sign = 1
            elif diff_bps <= -self._cross_deadband_bps:
                sign = -1
            else:
                sign = 0

            if sign != 0:
                if self._last_open_sign != 0 and sign != self._last_open_sign:
                    self._open_crosses += 1
                self._last_open_sign = sign

        # 3. Causal time-normalized dual-EMA chop detector (exact dt, >=100ms sampling)
        if self._ema_fast is None or self._ema_slow is None or self._last_ema_ts_ms is None:
            self._ema_fast = mid
            self._ema_slow = mid
            self._last_ema_ts_ms = ts_ms
        elif ts_ms - self._last_ema_ts_ms >= 100:
            dt_sec = (ts_ms - self._last_ema_ts_ms) / 1000.0
            alpha_fast = 1.0 - math.exp(-dt_sec / self._ema_fast_tau_sec)
            alpha_slow = 1.0 - math.exp(-dt_sec / self._ema_slow_tau_sec)
            self._ema_fast += alpha_fast * (mid - self._ema_fast)
            self._ema_slow += alpha_slow * (mid - self._ema_slow)
            self._last_ema_ts_ms = ts_ms

            if self._ema_slow > 0.0:
                ema_diff_bps = ((self._ema_fast - self._ema_slow) / self._ema_slow) * 10_000.0
                if ema_diff_bps >= self._ema_deadband_bps:
                    ema_sign = 1
                elif ema_diff_bps <= -self._ema_deadband_bps:
                    ema_sign = -1
                else:
                    ema_sign = 0

                if ema_sign != 0:
                    if self._last_ema_sign != 0 and ema_sign != self._last_ema_sign:
                        self._ema_flip_ts_ms.append(ts_ms)
                    self._last_ema_sign = ema_sign

        while (
            self._ema_flip_ts_ms
            and ts_ms - self._ema_flip_ts_ms[0] > self._chop_flip_window_ms
        ):
            self._ema_flip_ts_ms.popleft()

        self._last_ts_ms = ts_ms

    def is_chop(self) -> bool:
        """Return True when dual-EMA crossover whipsaw indicates a choppy regime."""
        return len(self._ema_flip_ts_ms) >= self._chop_min_flips
