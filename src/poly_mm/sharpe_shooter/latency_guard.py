"""Active CLOB latency guard (auto-pause/auto-resume) and clean PnL-only Telegram formatter."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any


def _median(vals: deque[float]) -> float:
    s = sorted(vals)
    return s[len(s) // 2]


@dataclass
class LatencyGuard:
    """Auto-pauses quoting/splitting on CLOB or exec RTT spikes, auto-resumes when healthy."""

    enabled: bool = True
    pause_clob_ms: float = 120.0
    resume_clob_ms: float = 80.0
    pause_cancel_ms: float = 250.0
    pause_place_ms: float = 450.0
    spike_exec_ms: float = 800.0
    spike_pause_sec: float = 20.0
    consecutive_bad: int = 2
    consecutive_ok: int = 3
    pause_min_sec: float = 30.0
    min_exec_samples: int = 3

    paused: bool = False
    pause_reason: str = ""
    paused_at: float = 0.0
    _active_pause_min_sec: float = 30.0
    last_probe_ms: float | None = None
    _bad_probe_streak: int = 0
    _ok_probe_streak: int = 0
    _probe_window: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    _cancel_window: deque[float] = field(default_factory=lambda: deque(maxlen=5))
    _place_window: deque[float] = field(default_factory=lambda: deque(maxlen=5))

    def on_probe(self, now_ts: float, clob_rtt_ms: float | None) -> str | None:
        """Record a periodic CLOB `/time` RTT sample (or None on timeout/error).

        Returns `"paused:<reason>"`, `"resumed:<reason>"`, or `None` if state did not change.
        """
        if not self.enabled:
            return None
        self.last_probe_ms = clob_rtt_ms
        if clob_rtt_ms is None or clob_rtt_ms > self.pause_clob_ms:
            self._bad_probe_streak += 1
            self._ok_probe_streak = 0
            if clob_rtt_ms is not None:
                self._probe_window.append(clob_rtt_ms)
            if not self.paused and self._bad_probe_streak >= self.consecutive_bad:
                self.paused = True
                self.paused_at = now_ts
                self._active_pause_min_sec = self.pause_min_sec
                val = "timeout" if clob_rtt_ms is None else f"{clob_rtt_ms:.0f}ms"
                self.pause_reason = (
                    f"clob_probe={val} > {self.pause_clob_ms:.0f}ms ({self._bad_probe_streak}x)"
                )
                return f"paused:{self.pause_reason}"
            return None

        self._probe_window.append(clob_rtt_ms)
        self._bad_probe_streak = 0
        if clob_rtt_ms <= self.resume_clob_ms:
            self._ok_probe_streak += 1
            if (
                self.paused
                and (now_ts - self.paused_at) >= self._active_pause_min_sec
                and self._ok_probe_streak >= self.consecutive_ok
            ):
                self.paused = False
                self.pause_reason = ""
                self._cancel_window.clear()
                self._place_window.clear()
                return f"resumed:clob_probe={clob_rtt_ms:.0f}ms ({self._ok_probe_streak}x ok)"
        else:
            self._ok_probe_streak = 0
        return None

    def on_exec_latency(self, now_ts: float, kind: str, rtt_ms: float) -> str | None:
        """Record live `place` or `cancel` RTT and pause on single spike or rolling median."""
        if not self.enabled:
            return None
        if kind == "cancel":
            self._cancel_window.append(rtt_ms)
        elif kind == "place":
            self._place_window.append(rtt_ms)
        else:
            return None

        # Single severe execution stall (>800ms) -> instant protective cooldown pause!
        if not self.paused and self.spike_exec_ms > 0 and rtt_ms > self.spike_exec_ms:
            self.paused = True
            self.paused_at = now_ts
            self._active_pause_min_sec = self.spike_pause_sec
            self._ok_probe_streak = 0
            self.pause_reason = f"{kind}_spike={rtt_ms:.0f}ms > {self.spike_exec_ms:.0f}ms"
            return f"paused:{self.pause_reason}"

        if kind == "cancel":
            if not self.paused and len(self._cancel_window) >= self.min_exec_samples:
                med = _median(self._cancel_window)
                if med > self.pause_cancel_ms:
                    self.paused = True
                    self.paused_at = now_ts
                    self._active_pause_min_sec = self.pause_min_sec
                    self._ok_probe_streak = 0
                    self.pause_reason = f"cancel_p50={med:.0f}ms > {self.pause_cancel_ms:.0f}ms"
                    return f"paused:{self.pause_reason}"
        elif kind == "place":
            if not self.paused and len(self._place_window) >= self.min_exec_samples:
                med = _median(self._place_window)
                if med > self.pause_place_ms:
                    self.paused = True
                    self.paused_at = now_ts
                    self._active_pause_min_sec = self.pause_min_sec
                    self._ok_probe_streak = 0
                    self.pause_reason = f"place_p50={med:.0f}ms > {self.pause_place_ms:.0f}ms"
                    return f"paused:{self.pause_reason}"
        return None

    def snapshot(self) -> dict[str, Any]:
        return {
            "paused": self.paused,
            "reason": self.pause_reason or None,
            "probe_ms": round(self.last_probe_ms, 1) if self.last_probe_ms is not None else None,
            "probe_p50_ms": round(_median(self._probe_window), 1) if self._probe_window else None,
        }


def format_pnl_tg_message(
    *,
    window_end_sec: int,
    winner_name: str,
    window_pnl: float,
    daily_pnl: float,
    daily_wins: int,
    daily_losses: int,
    total_pnl: float,
    free_usdc: float | None = None,
    tz_offset_hours: int = 8,
) -> str:
    """Format a compact, zero-clutter 3-line Telegram PnL card."""
    tz = timezone(timedelta(hours=tz_offset_hours))
    end_hhmm = datetime.fromtimestamp(window_end_sec, tz).strftime("%H:%M")
    icon = "🟢" if window_pnl > 1e-6 else ("🔴" if window_pnl < -1e-6 else "⚪")
    tot_trades = daily_wins + daily_losses
    wr_str = f" · {100.0 * daily_wins / tot_trades:.0f}%" if tot_trades > 0 else ""
    line1 = f"{icon} {window_pnl:+.2f}U | BTC-5m {end_hhmm} ({winner_name}胜)"
    line2 = f"今日: {daily_pnl:+.2f}U ({daily_wins}胜{daily_losses}负{wr_str})"
    if free_usdc is not None:
        line3 = f"累计: {total_pnl:+.2f}U | 可用: {free_usdc:.2f}U"
    else:
        line3 = f"累计: {total_pnl:+.2f}U"
    return f"{line1}\n{line2}\n{line3}"
