"""Strictly causal real-time cross-asset (e.g. ETH vs BTC) momentum confirmation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

Outcome = Literal["Up", "Down"]


@dataclass(frozen=True, slots=True)
class CrossAssetSnapshot:
    """Strictly causal cross-asset momentum comparison at ``ts_ms``."""

    ts_ms: int
    ready: bool
    stale: bool
    primary_ret_bps: float
    ref_ret_bps: float
    lookback_sec: float

    def signed_primary_bps(self, side: Outcome) -> float:
        """Primary asset return signed in the direction of ``side``."""
        return self.primary_ret_bps if side == "Up" else -self.primary_ret_bps

    def signed_ref_bps(self, side: Outcome) -> float:
        """Reference asset (e.g. ETH) return signed in the direction of ``side``."""
        return self.ref_ret_bps if side == "Up" else -self.ref_ret_bps

    def relative_lead_bps(self, side: Outcome) -> float:
        """Reference outperformance in ``side``'s direction (``signed_ref - signed_primary``)."""
        return self.signed_ref_bps(side) - self.signed_primary_bps(side)

    def is_opposite(self, side: Outcome, deadband_bps: float = 0.5) -> bool:
        """True when primary moves meaningfully in ``side`` while reference moves opposite."""
        return (
            self.signed_primary_bps(side) > deadband_bps
            and self.signed_ref_bps(side) < -deadband_bps
        )


class CrossAssetConfirmMonitor:
    """Tracks aligned rolling returns of a primary asset (BTC) and reference asset (ETH)."""

    def __init__(
        self,
        lookback_sec: float = 60.0,
        max_stale_ms: int = 5000,
        retention_sec: float = 180.0,
    ) -> None:
        if lookback_sec <= 0.0:
            msg = f"lookback_sec must be > 0.0, got {lookback_sec}"
            raise ValueError(msg)
        if max_stale_ms <= 0:
            msg = f"max_stale_ms must be > 0, got {max_stale_ms}"
            raise ValueError(msg)
        self._lookback_sec = float(lookback_sec)
        self._lookback_ms = max(1, int(round(lookback_sec * 1000.0)))
        self._max_stale_ms = int(max_stale_ms)
        self._retention_ms = max(self._lookback_ms * 2, int(round(retention_sec * 1000.0)))

        self._primary: deque[tuple[int, float]] = deque()
        self._ref: deque[tuple[int, float]] = deque()

    @property
    def lookback_sec(self) -> float:
        return self._lookback_sec

    @staticmethod
    def _push(ring: deque[tuple[int, float]], price: float, ts_ms: int, retention_ms: int) -> None:
        if not math.isfinite(price) or price <= 0.0:
            return
        if ring:
            last_ts, _ = ring[-1]
            if ts_ms < last_ts:
                return
            if ts_ms == last_ts:
                ring[-1] = (ts_ms, float(price))
            else:
                ring.append((ts_ms, float(price)))
        else:
            ring.append((ts_ms, float(price)))

        cutoff = ts_ms - retention_ms
        # Keep one anchor sample strictly at or before cutoff so horizon lookup stays exact
        while len(ring) > 2 and ring[1][0] <= cutoff:
            ring.popleft()

    def update_primary(self, price: float, ts_ms: int) -> None:
        """Record a primary-asset (e.g. BTCUSDT) spot observation."""
        self._push(self._primary, price, int(ts_ms), self._retention_ms)

    def update_reference(self, price: float, ts_ms: int) -> None:
        """Record a reference-asset (e.g. ETHUSDT) spot observation."""
        self._push(self._ref, price, int(ts_ms), self._retention_ms)

    @staticmethod
    def _window_ret_bps(
        ring: deque[tuple[int, float]],
        ts_ms: int,
        lookback_ms: int,
    ) -> tuple[float, bool]:
        if len(ring) < 2:
            return (0.0, False)

        # Latest observation at or before ts_ms (strict causality)
        end_idx = -1
        for i in range(len(ring) - 1, -1, -1):
            if ring[i][0] <= ts_ms:
                end_idx = i
                break
        if end_idx <= 0:
            return (0.0, False)

        end_ts, end_px = ring[end_idx]
        target_ts = end_ts - lookback_ms

        # Find latest sample at or before target_ts; fall back to oldest if horizon >= 50% covered
        anchor_px: float | None = None
        anchor_ts: int | None = None
        for i in range(end_idx - 1, -1, -1):
            t_i, p_i = ring[i]
            if t_i <= target_ts:
                anchor_ts = t_i
                anchor_px = p_i
                break
        if anchor_px is None:
            anchor_ts, anchor_px = ring[0]

        span_ms = end_ts - anchor_ts
        if span_ms < 0.5 * lookback_ms or anchor_px <= 0.0:
            return (0.0, False)

        ret_bps = ((end_px - anchor_px) / anchor_px) * 10_000.0
        return (ret_bps, True)

    def snapshot(self, ts_ms: int) -> CrossAssetSnapshot:
        """Build a causal ``CrossAssetSnapshot`` at ``ts_ms``."""
        ts_i = int(ts_ms)
        if not self._primary or not self._ref:
            return CrossAssetSnapshot(
                ts_ms=ts_i,
                ready=False,
                stale=True,
                primary_ret_bps=0.0,
                ref_ret_bps=0.0,
                lookback_sec=self._lookback_sec,
            )

        p_latest_ts = self._primary[-1][0]
        r_latest_ts = self._ref[-1][0]
        stale = (
            (ts_i - p_latest_ts) > self._max_stale_ms
            or (ts_i - r_latest_ts) > self._max_stale_ms
        )
        if stale:
            return CrossAssetSnapshot(
                ts_ms=ts_i,
                ready=False,
                stale=True,
                primary_ret_bps=0.0,
                ref_ret_bps=0.0,
                lookback_sec=self._lookback_sec,
            )

        p_ret, p_ok = self._window_ret_bps(self._primary, ts_i, self._lookback_ms)
        r_ret, r_ok = self._window_ret_bps(self._ref, ts_i, self._lookback_ms)
        ready = p_ok and r_ok
        return CrossAssetSnapshot(
            ts_ms=ts_i,
            ready=ready,
            stale=False,
            primary_ret_bps=p_ret if ready else 0.0,
            ref_ret_bps=r_ret if ready else 0.0,
            lookback_sec=self._lookback_sec,
        )

    def reset(self) -> None:
        """Clear both asset return rings."""
        self._primary.clear()
        self._ref.clear()


__all__ = [
    "CrossAssetConfirmMonitor",
    "CrossAssetSnapshot",
]
