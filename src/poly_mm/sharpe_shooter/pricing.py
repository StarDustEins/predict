"""Exact closed-form 60s-TWAP Black-Scholes pricer & sub-second BTC spot shock tracker."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


@dataclass(frozen=True, slots=True)
class FairSnapshot:
    fair_up: float
    fair_down: float
    sigma_per_sqrt_sec: float
    t_eff_sec: float
    anchor_price: float | None
    spot_price: float
    adverse_up_bps: float  # Max upward surge in window (bps >= 0; hurts Up seller)
    adverse_down_bps: float  # Max downward drop in window (bps >= 0; hurts Down seller)


class SpotTwapTracker:
    """Maintains 1s spot history (60s TWAP + RV15) and sub-second ticks (shock cancel)."""

    def __init__(
        self,
        *,
        vol_lookback_sec: int = 900,
        vol_scale: float = 1.0,
        default_sigma: float = 0.00012,
        min_sigma: float = 0.00005,
        max_sigma: float = 0.00100,
    ) -> None:
        self._vol_lookback_sec = vol_lookback_sec
        self._vol_scale = vol_scale
        self._default_sigma = default_sigma
        self._min_sigma = min_sigma
        self._max_sigma = max_sigma

        # Integer unix second -> last observed spot price in that second
        self._sec_prices: dict[int, float] = {}
        self._max_keep_sec = max(vol_lookback_sec + 600, 1800)
        # Sub-second ring buffer: (ts_float, price) for fast 1-3s shock detection
        self._ticks: deque[tuple[float, float]] = deque(maxlen=4000)
        self._last_ts: float = 0.0
        self._last_price: float = 0.0
        self._cached_rv_min: int = -1
        self._cached_sigma: float = default_sigma

    @property
    def last_ts(self) -> float:
        return self._last_ts

    @property
    def last_price(self) -> float:
        return self._last_price

    @property
    def second_count(self) -> int:
        return len(self._sec_prices)

    def seed_second_prices(self, pairs: list[tuple[int, float]]) -> None:
        """Warm up from historical 1s/1m Binance klines so RV15 and TWAP are ready at t=0."""
        for sec, price in pairs:
            if price > 0:
                self._sec_prices[int(sec)] = float(price)
        if pairs:
            last_sec, last_px = max(pairs, key=lambda x: x[0])
            if last_sec >= self._last_ts:
                self._last_ts = float(last_sec)
                self._last_price = float(last_px)
                self._ticks.append((float(last_sec), float(last_px)))
        self._cached_rv_min = -1
        self._prune(int(self._last_ts))

    def on_tick(self, ts: float, price: float) -> None:
        if price <= 0:
            return
        sec = int(ts)
        # Forward-fill small gaps (<=5s) so 1s TWAP sampling stays continuous
        if self._last_ts > 0:
            prev_sec = int(self._last_ts)
            if 1 < sec - prev_sec <= 5:
                for fill_sec in range(prev_sec + 1, sec):
                    self._sec_prices.setdefault(fill_sec, self._last_price)
        self._sec_prices[sec] = price
        self._ticks.append((ts, price))
        if ts >= self._last_ts:
            self._last_ts = ts
            self._last_price = price
        if sec % 60 == 0:
            self._prune(sec)

    def _prune(self, now_sec: int) -> None:
        cutoff = now_sec - self._max_keep_sec
        if len(self._sec_prices) > self._max_keep_sec + 120:
            old = [k for k in self._sec_prices if k < cutoff]
            for k in old:
                del self._sec_prices[k]

    def sigma_per_sqrt_sec(self, now_sec: int) -> float:
        minute_key = now_sec // 60
        if minute_key == self._cached_rv_min:
            return self._cached_sigma
        s2 = 0.0
        n = 0
        start = now_sec - self._vol_lookback_sec
        for t in range(start, now_sec):
            p0 = self._sec_prices.get(t)
            p1 = self._sec_prices.get(t + 1)
            if p0 and p1 and p0 > 0 and p1 > 0:
                r = math.log(p1 / p0)
                s2 += r * r
                n += 1
        if n >= 60:
            raw = math.sqrt(s2 / n) * self._vol_scale
        else:
            raw = self._default_sigma * self._vol_scale
        sig = min(max(raw, self._min_sigma), self._max_sigma)
        self._cached_rv_min = minute_key
        self._cached_sigma = sig
        return sig

    def adverse_shock_bps(self, now_ts: float, window_sec: float) -> tuple[float, float]:
        """Return `(up_surge_bps, down_drop_bps)` over `[now_ts - window_sec, now_ts]`.

        Uses exact window min/max so both steady moves AND sharp whipsaws trigger emergency cancel.
        """
        if self._last_price <= 0 or not self._ticks:
            return 0.0, 0.0
        cutoff = now_ts - window_sec
        lo = self._last_price
        hi = self._last_price
        for ts, px in reversed(self._ticks):
            if ts < cutoff:
                # Include one immediate boundary tick only if it is within 1s of cutoff
                if cutoff - ts <= 1.0:
                    if px < lo:
                        lo = px
                    if px > hi:
                        hi = px
                break
            if px < lo:
                lo = px
            if px > hi:
                hi = px
        up_bps = max(0.0, (self._last_price / lo - 1.0) * 10_000.0) if lo > 0 else 0.0
        dn_bps = max(0.0, (1.0 - self._last_price / hi) * 10_000.0) if hi > 0 else 0.0
        return up_bps, dn_bps

    def _window_mean(self, start_sec: int, end_sec: int) -> tuple[float, int]:
        """Average of recorded 1s spot prices in half-open [start_sec, end_sec)."""
        total = 0.0
        count = 0
        last_seen: float | None = None
        for t in range(start_sec, end_sec):
            px = self._sec_prices.get(t)
            if px is not None:
                last_seen = px
                total += px
                count += 1
            elif last_seen is not None:
                total += last_seen
                count += 1
        if count == 0:
            return 0.0, 0
        return total / count, count

    def compute_fair(
        self,
        *,
        now_ts: float,
        window_start_sec: int,
        interval_sec: int = 300,
        twap_sec: int = 60,
        shock_window_sec: float = 2.0,
    ) -> FairSnapshot | None:
        """Exact closed-form Pre-60s TWAP -> Last-60s TWAP Black-Scholes probability.

        Contract settles Up iff TWAP[ws + interval - 60, ws + interval) >= TWAP[ws - 60, ws).
        """
        if self._last_price <= 0:
            return None
        dt = now_ts - float(window_start_sec)
        now_sec = int(now_ts)
        s_now = self._last_price
        sig = self.sigma_per_sqrt_sec(now_sec)
        adv_up_bps, adv_dn_bps = self.adverse_shock_bps(now_ts, shock_window_sec)
        w = float(twap_sec)
        # Variance contribution of a full `w`-second TWAP window is w / 3.
        twap_var_full = w / 3.0

        if dt < -w:
            # Before opening TWAP begins: fair is 50/50
            return FairSnapshot(
                fair_up=0.5,
                fair_down=0.5,
                sigma_per_sqrt_sec=sig,
                t_eff_sec=float(interval_sec) - w + 2.0 * twap_var_full,
                anchor_price=None,
                spot_price=s_now,
                adverse_up_bps=adv_up_bps,
                adverse_down_bps=adv_dn_bps,
            )

        if dt < 0.0:
            # Opening 60s TWAP [ws - 60, ws) is partially observed!
            el = max(0.0, w + dt)
            obs_mean, obs_cnt = self._window_mean(window_start_sec - twap_sec, now_sec + 1)
            if obs_cnt < 3 or obs_mean <= 0:
                return None
            # E[S_T - K | F_t] = (el / w) * (S_now - M_open_obs)
            mu = (el / w) * math.log(s_now / obs_mean)
            # Remaining variance time:
            #   from t to ws: twap_var_full - el^3 / (3 * w^2)
            #   from ws to ws + interval - w: interval - w
            #   closing TWAP: twap_var_full
            t_eff = (interval_sec - w) + 2.0 * twap_var_full - (el**3) / (3.0 * w * w)
            denom = sig * math.sqrt(max(t_eff, 1e-6))
            fair_up = norm_cdf(mu / denom) if denom > 0 else (1.0 if mu >= 0 else 0.0)
            return FairSnapshot(
                fair_up=fair_up,
                fair_down=1.0 - fair_up,
                sigma_per_sqrt_sec=sig,
                t_eff_sec=t_eff,
                anchor_price=obs_mean,
                spot_price=s_now,
                adverse_up_bps=adv_up_bps,
                adverse_down_bps=adv_dn_bps,
            )

        # Opening TWAP K = TWAP[ws - 60, ws) is now 100% locked!
        k_mean, k_cnt = self._window_mean(window_start_sec - twap_sec, window_start_sec)
        # Require at least 75% of opening TWAP seconds observed (no blind guessing!)
        if k_cnt < int(twap_sec * 0.75) or k_mean <= 0:
            return None

        close_twap_start = window_start_sec + interval_sec - twap_sec
        rem_sec = float(window_start_sec + interval_sec) - now_ts
        if rem_sec <= 0.0:
            c_mean, c_cnt = self._window_mean(close_twap_start, window_start_sec + interval_sec)
            if c_cnt == 0:
                c_mean = s_now
            fair_up = 1.0 if c_mean >= k_mean else 0.0
            return FairSnapshot(
                fair_up=fair_up,
                fair_down=1.0 - fair_up,
                sigma_per_sqrt_sec=sig,
                t_eff_sec=0.0,
                anchor_price=k_mean,
                spot_price=s_now,
                adverse_up_bps=adv_up_bps,
                adverse_down_bps=adv_dn_bps,
            )

        if rem_sec >= w:
            mu = math.log(s_now / k_mean)
            t_eff = rem_sec - (w - twap_var_full)  # R - 40 for w=60
        else:
            el_c = max(0.0, w - rem_sec)
            c_mean, c_cnt = self._window_mean(close_twap_start, now_sec)
            if c_cnt > 0 and el_c > 0:
                e_st = (c_mean * el_c + s_now * rem_sec) / w
            else:
                e_st = s_now
            mu = math.log(e_st / k_mean)
            t_eff = (rem_sec**3) / (3.0 * w * w)  # R^3 / 10800 for w=60

        denom = sig * math.sqrt(max(t_eff, 1e-6))
        fair_up = norm_cdf(mu / denom) if denom > 0 else (1.0 if mu >= 0 else 0.0)
        return FairSnapshot(
            fair_up=fair_up,
            fair_down=1.0 - fair_up,
            sigma_per_sqrt_sec=sig,
            t_eff_sec=t_eff,
            anchor_price=k_mean,
            spot_price=s_now,
            adverse_up_bps=adv_up_bps,
            adverse_down_bps=adv_dn_bps,
        )
