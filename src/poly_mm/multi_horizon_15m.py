"""Multi-Horizon BTC 15m Alpha State Machine (`C1_MultiHorizon_Core` & `D2_MultiHorizon_Sc2`).

Implements the OOS-validated BTC 15m balanced max-PnL architecture from
``docs/research/new_15m_20261210/02_new_15m_alpha_discovery.md`` (Section 6):

1. **100% Buy-Only & 100% Hold-to-Settlement**: NEVER emits ``SELL``, ``TP_LOCK``,
   ``SOFT_SL``, or ``HARD_SL``.
2. **Blended Volatility + Student-t(12) Fair Probability**: ``65% RV60 + 35% DVOL``
   (fail-open to ``RV60 -> HarMr1hTracker -> default``) with causal ``spot_open``
   anchor (rejecting dirty mid-window fallbacks).
3. **Bounded Multi-Horizon Directional Tilt**: combines ``ETH 30s lead``,
   ``perp_spot_basis_bps``, and causal ``1h`` BTC spot return, each failing open to
   ``0.0`` when stale or unavailable.
4. **Mispriced Mid-to-Favorite Core (`[0.45, 0.84]`) + Optional Impulse-Confirmed
   Tranche-2 Dip Scaling**: dynamic EV-capped FAK limit pricing, exponential FAK
   rejection backoff, 20s frozen-book guard, and Capped-Edge Calibrated Kelly sizing
   with CPPI drawdown braking.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.cross_asset import CrossAssetConfirmMonitor, CrossAssetSnapshot
from poly_mm.har_mr_1h import MS_PER_MIN, NS_PER_MS, NS_PER_SEC, HarMr1hTracker
from poly_mm.intel import (
    MarketIntelSnapshot,
    compute_calibrated_kelly_shares,
    student_t_cdf_df12,
)
from poly_mm.pricing import compute_ev_capped_taker_limit, effective_taker_price
from poly_mm.strategies.state_machine_base import BaseBuyOnlyStateMachine

_HARD_DUST_FLOOR = 0.14
_SPOT_STALE_SEC = 5.0


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


@dataclass(frozen=True, slots=True)
class MultiHorizonFairValue:
    """Point-in-time valuation and tilt diagnostics for ``MultiHorizon15mStateMachine``."""

    p_fair_up: float
    p_model_up: float
    p_model_dn: float
    delta_p_up: float
    delta_p_dn: float
    eth_lead_up_bps: float
    basis_bps: float
    r1h_up_bps: float
    sigma_1m_bps: float
    vol_source: str
    tau_min: float
    z_up: float


class MultiHorizon15mParams(BaseModel):
    """Strict Pydantic v2 parameter schema for :class:`MultiHorizon15mStateMachine`."""

    model_config = ConfigDict(extra="forbid")

    # Market & fee schedule
    interval_mins: int = Field(default=15)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)

    # Entry timing & price band
    entry_start_sec: float = Field(default=20.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=120.0, ge=0.0)
    entry_min_price: float = Field(default=0.45, ge=_HARD_DUST_FLOOR, lt=0.94)
    entry_max_price: float = Field(default=0.84, gt=_HARD_DUST_FLOOR, le=0.94)
    early_fav_cutoff_sec: float = Field(default=0.0, ge=0.0, le=900.0)
    early_fav_max_price: float = Field(default=0.65, gt=_HARD_DUST_FLOOR, le=0.94)

    # Book hygiene & frozen-book guards
    max_book_spread: float = Field(default=0.045, gt=0.0, le=0.50)
    min_complement_ask_sum: float = Field(default=0.94, gt=0.0, le=1.20)
    max_complement_ask_sum: float = Field(default=1.08, gt=0.50, le=1.50)
    max_book_frozen_sec: float = Field(default=20.0, gt=0.0, le=300.0)
    min_book_updates_before_entry: int = Field(default=2, ge=1, le=20)
    min_observed_ask_range: float = Field(default=0.03, ge=0.0, le=0.50)

    # Volatility & causal open anchor
    vol_mode: Literal["rv60_dvol_65_35", "rv60_only", "har_only"] = "rv60_dvol_65_35"
    vol_mult: float = Field(default=1.0, gt=0.1, le=3.0)
    min_sigma_1m_bps: float = Field(default=4.0, gt=0.0)
    max_sigma_1m_bps: float = Field(default=45.0, gt=0.0)
    default_sigma_1m_bps: float = Field(default=8.0, gt=0.0)
    twap_open_sec: float = Field(default=0.0, ge=0.0, le=300.0)

    # Edge & bounded multi-horizon directional tilt
    min_taker_ev: float = Field(default=0.05, ge=0.0, le=0.50)
    tilt_eth_lead30_weight: float = Field(default=0.012, ge=0.0, le=0.20)
    tilt_eth_lead30_scale_bps: float = Field(default=15.0, gt=0.0)
    tilt_basis_weight: float = Field(default=0.012, ge=0.0, le=0.20)
    tilt_basis_scale_bps: float = Field(default=6.0, gt=0.0)
    tilt_1h_spot_weight: float = Field(default=0.010, ge=0.0, le=0.20)
    tilt_1h_spot_scale_bps: float = Field(default=30.0, gt=0.0)
    intel_ttl_sec: float = Field(default=180.0, ge=1.0, le=3600.0)

    # Dynamic EV-capped FAK execution & fill bounds
    taker_slip_cap: float = Field(default=0.03, ge=0.0, le=0.50)
    slip_ev_fraction: float = Field(default=0.45, ge=0.0, le=1.0)
    min_post_slip_ev: float = Field(default=0.03, ge=0.0, le=0.50)
    max_fill_price: float = Field(default=0.94, ge=_HARD_DUST_FLOOR, le=0.99)
    min_fill_price: float = Field(default=0.14, ge=0.01, le=0.94)

    # Tranche-2 dip scaling (1 = C1_MultiHorizon_Core, 2 = D2_MultiHorizon_Sc2)
    max_entries_per_window: int = Field(default=1, ge=1, le=4)
    scale_min_drop: float = Field(default=0.14, ge=0.0, le=0.50)
    scale_min_price: float = Field(default=0.25, ge=_HARD_DUST_FLOOR, le=0.94)
    scale_max_price: float = Field(default=0.78, ge=_HARD_DUST_FLOOR, le=0.94)
    scale_min_impulse_bps: float = Field(default=1.5, ge=0.0, le=100.0)
    scale_impulse_lookback_sec: float = Field(default=10.0, gt=0.0, le=120.0)
    scale_min_ev: float = Field(default=0.07, ge=0.0, le=0.50)

    # Calibrated fractional Kelly & CPPI sizing
    kelly_fraction: float = Field(default=0.30, gt=0.0, le=1.0)
    edge_shrink: float = Field(default=0.65, gt=0.0, le=1.0)
    edge_cap: float = Field(default=0.09, gt=0.0, le=0.50)
    max_single_risk_pct: float = Field(default=0.12, gt=0.0, le=0.50)
    free_reserve_pct: float = Field(default=0.05, ge=0.0, le=0.50)
    min_order_shares: float = Field(default=5.0, ge=1.0)
    max_order_shares: float = Field(default=40.0, ge=1.0)
    default_equity_usdc: float = Field(default=100.0, gt=0.0)
    cppi_enabled: bool = True

    # Merge & order lifecycle
    min_merge_shares: float = Field(default=1.0, gt=0.0)
    taker_inflight_timeout_sec: float = Field(default=8.0, gt=0.0, le=60.0)
    fak_reject_backoff_ms: tuple[int, ...] = (250, 500, 1000, 2000, 4000)

    @model_validator(mode="after")
    def _validate(self) -> MultiHorizon15mParams:
        if self.interval_mins != 15:
            msg = f"MultiHorizon15mParams requires interval_mins == 15, got {self.interval_mins}"
            raise ValueError(msg)
        if self.entry_min_price < _HARD_DUST_FLOOR - 1e-9:
            msg = f"entry_min_price ({self.entry_min_price}) must be >= {_HARD_DUST_FLOOR}"
            raise ValueError(msg)
        if self.entry_min_price >= self.entry_max_price:
            msg = (
                f"entry_min_price ({self.entry_min_price}) must be "
                f"< entry_max_price ({self.entry_max_price})"
            )
            raise ValueError(msg)
        if self.entry_max_price > 0.94 + 1e-9:
            msg = f"entry_max_price ({self.entry_max_price}) must be <= 0.94"
            raise ValueError(msg)
        dur_sec = float(self.interval_mins * 60)
        if self.entry_start_sec + self.entry_cutoff_sec >= dur_sec:
            msg = (
                f"entry_start_sec ({self.entry_start_sec}) + entry_cutoff_sec "
                f"({self.entry_cutoff_sec}) must be < window duration ({dur_sec}s)"
            )
            raise ValueError(msg)
        if self.min_sigma_1m_bps > self.max_sigma_1m_bps:
            msg = "min_sigma_1m_bps must be <= max_sigma_1m_bps"
            raise ValueError(msg)
        if self.min_complement_ask_sum >= self.max_complement_ask_sum:
            msg = "min_complement_ask_sum must be < max_complement_ask_sum"
            raise ValueError(msg)
        if self.min_fill_price > self.max_fill_price:
            msg = "min_fill_price must be <= max_fill_price"
            raise ValueError(msg)
        if self.scale_min_price > self.scale_max_price:
            msg = "scale_min_price must be <= scale_max_price"
            raise ValueError(msg)
        if self.min_order_shares > self.max_order_shares:
            msg = "min_order_shares must be <= max_order_shares"
            raise ValueError(msg)
        if any(ms < 0 for ms in self.fak_reject_backoff_ms):
            msg = "fak_reject_backoff_ms entries must be >= 0"
            raise ValueError(msg)
        return self


class MultiHorizon15mStateMachine(BaseBuyOnlyStateMachine):
    """Strictly causal, 100% Buy-Only, Hold-to-Settlement BTC 15m state machine."""

    EXTRA_MECHANISM_REASONS = frozenset({"insufficient_l1_depth", "book_frozen"})

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: MultiHorizon15mParams,
        *,
        har_tracker: HarMr1hTracker | None = None,
        cross_asset_monitor: CrossAssetConfirmMonitor | None = None,
    ) -> None:
        super().__init__(
            condition_id=condition_id,
            window_start_ns=window_start_ns,
            window_end_ns=window_end_ns,
            order_size=params.min_order_shares,
            max_net_shares=params.max_order_shares * params.max_entries_per_window,
            min_merge_shares=params.min_merge_shares,
            fak_backoff_ms=params.fak_reject_backoff_ms,
            max_entries_per_window=params.max_entries_per_window,
        )
        self.params = params
        self.tracker = har_tracker if har_tracker is not None else HarMr1hTracker()
        self._cross_asset_monitor = cross_asset_monitor
        self._intel: MarketIntelSnapshot | None = None

        # Live/paper bankroll context for calibrated Kelly + CPPI
        self._equity_usdc: float = float(params.default_equity_usdc)
        self._free_usdc: float = float(params.default_equity_usdc)
        self._peak_equity_usdc: float = float(params.default_equity_usdc)

        # Causal spot anchor & compact ring buffer (10s impulse + optional TWAP open + 1h open)
        self._spot_open_locked_from_twap: bool = False
        self._spot_hist: deque[tuple[int, float]] = deque()
        max_hist_sec = max(
            65.0,
            params.twap_open_sec + 15.0,
            params.scale_impulse_lookback_sec + 15.0,
        )
        self._spot_hist_max_ns: int = int(max_hist_sec * NS_PER_SEC)
        self._hour_opens: dict[int, float] = {}
        self._last_spot_px: float | None = None
        self._last_spot_ts_ns: int = 0

        # Book hygiene / frozen-book guard state
        self._last_book_tuple: tuple[float, float, float, float] | None = None
        self._last_book_change_ns: int = 0
        self._book_update_count: int = 0
        self._min_up_ask: float = math.inf
        self._max_up_ask: float = -math.inf
        self._min_dn_ask: float = math.inf
        self._max_dn_ask: float = -math.inf

        # Tranche tracking & telemetry
        self._first_entry_side: _sm.Outcome | None = None
        self._first_fill_ask: float | None = None
        self._window_cost_usdc: float = 0.0
        self._last_fv: MultiHorizonFairValue | None = None
        self.last_entry_reason: str | None = None

        self._refresh_exact_spot_open()

    # ------------------------------------------------------------------
    # Bankroll, Sizing & MarketIntel Hooks
    # ------------------------------------------------------------------

    def set_bankroll_context(
        self,
        equity_usdc: float,
        free_usdc: float,
        peak_equity_usdc: float | None = None,
    ) -> None:
        """Inject live/paper equity, free USDC, and HWM peak equity for Kelly + CPPI."""
        if math.isfinite(equity_usdc) and equity_usdc >= 0.0:
            self._equity_usdc = float(equity_usdc)
        if math.isfinite(free_usdc) and free_usdc >= 0.0:
            self._free_usdc = float(free_usdc)
        if (
            peak_equity_usdc is not None
            and math.isfinite(peak_equity_usdc)
            and peak_equity_usdc > 0.0
        ):
            self._peak_equity_usdc = max(float(peak_equity_usdc), self._equity_usdc)
        else:
            self._peak_equity_usdc = max(self._peak_equity_usdc, self._equity_usdc)

    set_equity_context = set_bankroll_context

    def set_unfrozen_sizing(self, decision: Any) -> bool:
        """Capture BankrollTracker SizingDecision equity without overriding Kelly sizing."""
        if decision is None:
            return False
        eq = getattr(decision, "equity_usdc", None)
        free = getattr(decision, "free_usdc", None)
        peak = getattr(decision, "peak_equity_usdc", None)
        if eq is not None and free is not None:
            self.set_bankroll_context(
                float(eq),
                float(free),
                float(peak) if peak is not None else None,
            )
        self.sizing_decision = decision
        if self.sizing_frozen or self.maker_fills or self.taker_fills:
            return False
        self.effective_max_net_shares = max(
            self.effective_max_net_shares,
            self.params.max_order_shares * self.params.max_entries_per_window,
        )
        return True

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach the latest immutable ``MarketIntelSnapshot`` (non-blocking)."""
        self._intel = snap

    # ------------------------------------------------------------------
    # Causal Spot Anchor, Volatility & Fair Value
    # ------------------------------------------------------------------

    def _compute_preopen_twap(self, ts_ns: int | None = None) -> float | None:
        """Compute causal TWAP spot strictly over [start - twap_open_sec, start]."""
        twap_sec = self.params.twap_open_sec
        if twap_sec <= 0.0 or self.window_start_ns <= 0 or not self._spot_hist:
            return None
        if ts_ns is not None and ts_ns < self.window_start_ns:
            return None
        t0 = self.window_start_ns - int(twap_sec * NS_PER_SEC)
        t1 = self.window_start_ns
        pts = [(t, p) for t, p in self._spot_hist if t0 <= t <= t1 and p > 0.0]
        if len(pts) < 3:
            return None
        wsum = 0.0
        cov = 0.0
        for i in range(len(pts)):
            cur_t, cur_p = pts[i]
            nxt_t = pts[i + 1][0] if i + 1 < len(pts) else t1
            dt = max(0.0, (nxt_t - cur_t) / 1e9)
            if dt > 0.0:
                wsum += cur_p * dt
                cov += dt
        if cov >= min(20.0, twap_sec * 0.35) and wsum > 0.0:
            return wsum / cov
        return None

    def _lookup_tracker_window_open(self) -> float | None:
        if self.window_start_ns <= 0:
            return None
        start_ms = self.window_start_ns // NS_PER_MS
        bar_map = getattr(self.tracker, "_bar_by_open_ms", None)
        if self.params.twap_open_sec > 0.0 and isinstance(bar_map, dict):
            prev_bar = bar_map.get(start_ms - MS_PER_MIN)
            if prev_bar is not None and prev_bar.close > 0.0:
                ohlc4 = 0.25 * (prev_bar.open + prev_bar.high + prev_bar.low + prev_bar.close)
                if math.isfinite(ohlc4) and ohlc4 > 0.0:
                    return float(ohlc4)
        hr_open = self.tracker.get_hour_open(self.window_start_ns)
        if hr_open is not None and hr_open > 0.0:
            return float(hr_open)
        if isinstance(bar_map, dict):
            bar = bar_map.get(start_ms)
            if bar is not None and bar.open > 0.0:
                return float(bar.open)
            prev_bar = bar_map.get(start_ms - MS_PER_MIN)
            if prev_bar is not None and prev_bar.close > 0.0:
                return float(prev_bar.close)
        return None

    def _refresh_exact_spot_open(self, ts_ns: int | None = None) -> None:
        if self._spot_open_locked_from_twap and self.spot_open is not None and self.spot_open > 0.0:
            return
        if self.params.twap_open_sec > 0.0:
            twap = self._compute_preopen_twap(ts_ns)
            if twap is not None and math.isfinite(twap) and twap > 0.0:
                self.spot_open = float(twap)
                self._spot_open_locked_from_twap = True
                return
        if self.spot_open is not None and self.spot_open > 0.0:
            return
        seeded = self._lookup_tracker_window_open()
        if seeded is not None and math.isfinite(seeded) and seeded > 0.0:
            self.spot_open = seeded

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        """Anchor window open spot price while rejecting dirty mid-window fallbacks."""
        self._refresh_exact_spot_open(self._now_ns if self._now_ns > 0 else None)
        if self._spot_open_locked_from_twap and self.spot_open is not None:
            return
        if not clean:
            return
        if math.isfinite(spot_open) and spot_open > 0.0:
            if self.params.twap_open_sec > 0.0:
                self.spot_open = float(spot_open)
                self._spot_open_locked_from_twap = True
            elif self.spot_open is None or self.spot_open <= 0.0:
                self.spot_open = float(spot_open)

    def _causal_impulse_up_bps(self, ts_ns: int, current_spot: float) -> float | None:
        if current_spot <= 0.0 or not self._spot_hist:
            return None
        target_ns = ts_ns - int(self.params.scale_impulse_lookback_sec * NS_PER_SEC)
        past_px: float | None = None
        for h_ts, h_px in self._spot_hist:
            if h_ts <= target_ns:
                past_px = h_px
            else:
                break
        if past_px is None or past_px <= 0.0:
            return None
        return math.log(current_spot / past_px) * 1e4

    def _compute_sigma_1m_bps(self, ts_ns: int) -> tuple[float, str]:
        """Return ``(clamped_sigma_1m_bps, vol_source)``."""
        p = self.params
        snap = self._intel
        ttl = p.intel_ttl_sec

        rv60: float | None = None
        dvol: float | None = None
        if snap is not None:
            if (
                snap.is_binance_fresh(ts_ns, ttl)
                and snap.spot_rv_60m_bps is not None
                and math.isfinite(snap.spot_rv_60m_bps)
                and snap.spot_rv_60m_bps > 0.0
            ):
                rv60 = float(snap.spot_rv_60m_bps)
            if (
                snap.is_dvol_fresh(ts_ns, ttl)
                and snap.dvol_1m_bps is not None
                and math.isfinite(snap.dvol_1m_bps)
                and snap.dvol_1m_bps > 0.0
            ):
                dvol = float(snap.dvol_1m_bps)

        if p.vol_mode == "rv60_dvol_65_35":
            if rv60 is not None and dvol is not None:
                raw = 0.65 * rv60 + 0.35 * dvol
                src = "rv60_dvol_65_35"
            elif rv60 is not None:
                raw = rv60
                src = "rv60"
            else:
                raw = self.tracker.estimate_sigma_1m_bps(
                    ts_ns,
                    min_sigma_1m_bps=p.min_sigma_1m_bps,
                    max_sigma_1m_bps=p.max_sigma_1m_bps,
                    default_sigma_1m_bps=p.default_sigma_1m_bps,
                )
                causal_bars = [b for b in self.tracker.bars if b.close_ns <= ts_ns]
                src = "har_fallback" if len(causal_bars) >= 5 else "default"
        elif p.vol_mode == "rv60_only":
            if rv60 is not None:
                raw = rv60
                src = "rv60"
            else:
                raw = self.tracker.estimate_sigma_1m_bps(
                    ts_ns,
                    min_sigma_1m_bps=p.min_sigma_1m_bps,
                    max_sigma_1m_bps=p.max_sigma_1m_bps,
                    default_sigma_1m_bps=p.default_sigma_1m_bps,
                )
                causal_bars = [b for b in self.tracker.bars if b.close_ns <= ts_ns]
                src = "har_fallback" if len(causal_bars) >= 5 else "default"
        else:  # "har_only"
            raw = self.tracker.estimate_sigma_1m_bps(
                ts_ns,
                min_sigma_1m_bps=p.min_sigma_1m_bps,
                max_sigma_1m_bps=p.max_sigma_1m_bps,
                default_sigma_1m_bps=p.default_sigma_1m_bps,
            )
            causal_bars = [b for b in self.tracker.bars if b.close_ns <= ts_ns]
            src = "har_only" if len(causal_bars) >= 5 else "default"

        clamped = _clamp(raw * p.vol_mult, p.min_sigma_1m_bps, p.max_sigma_1m_bps)
        return (clamped, src)

    def _resolve_eth_lead_up_bps(
        self,
        ts_ns: int,
        cross_asset: CrossAssetSnapshot | float | None,
    ) -> float:
        if cross_asset is not None:
            if isinstance(cross_asset, CrossAssetSnapshot):
                if cross_asset.ready and not cross_asset.stale:
                    val = cross_asset.relative_lead_bps("Up")
                    return float(val) if math.isfinite(val) else 0.0
                return 0.0
            if isinstance(cross_asset, (int, float)) and math.isfinite(float(cross_asset)):
                return float(cross_asset)
            return 0.0
        if self._cross_asset_monitor is not None:
            ca = self._cross_asset_monitor.snapshot(ts_ns // NS_PER_MS)
            if ca.ready and not ca.stale:
                val = ca.relative_lead_bps("Up")
                return float(val) if math.isfinite(val) else 0.0
        return 0.0

    def _resolve_basis_bps(self, ts_ns: int) -> float:
        snap = self._intel
        if (
            snap is not None
            and snap.is_binance_fresh(ts_ns, self.params.intel_ttl_sec)
            and snap.perp_spot_basis_bps is not None
            and math.isfinite(snap.perp_spot_basis_bps)
        ):
            return float(snap.perp_spot_basis_bps)
        return 0.0

    def _resolve_r1h_up_bps(self, ts_ns: int, spot_px: float) -> float:
        if spot_px <= 0.0 or ts_ns <= 0:
            return 0.0
        hour_ns = 3600 * NS_PER_SEC
        hour_start_ns = (ts_ns // hour_ns) * hour_ns
        hour_open = self.tracker.get_hour_open(hour_start_ns)
        if hour_open is None or hour_open <= 0.0:
            hour_open = self._hour_opens.get(hour_start_ns)
        if hour_open is None or not math.isfinite(hour_open) or hour_open <= 0.0:
            return 0.0
        return math.log(spot_px / hour_open) * 10_000.0

    def _compute_fair_value(
        self,
        ts_ns: int,
        spot_px: float,
        cross_asset: CrossAssetSnapshot | float | None = None,
    ) -> MultiHorizonFairValue:
        assert self.spot_open is not None and self.spot_open > 0.0
        p = self.params
        sigma_1m_bps, vol_src = self._compute_sigma_1m_bps(ts_ns)
        tau_min = max(1e-4, (self.window_end_ns - ts_ns) / (60.0 * NS_PER_SEC))
        sigma_tau = (sigma_1m_bps / 10_000.0) * math.sqrt(tau_min)
        log_moneyness = math.log(spot_px / self.spot_open)
        z_up = (log_moneyness - 0.5 * sigma_tau * sigma_tau) / max(sigma_tau, 1e-9)
        p_fair_up = _clamp(student_t_cdf_df12(z_up), 0.001, 0.999)
        p_fair_dn = 1.0 - p_fair_up

        eth_lead_up_bps = self._resolve_eth_lead_up_bps(ts_ns, cross_asset)
        basis_bps = self._resolve_basis_bps(ts_ns)
        r1h_up_bps = self._resolve_r1h_up_bps(ts_ns, spot_px)

        delta_up = (
            p.tilt_eth_lead30_weight
            * _clamp(eth_lead_up_bps / p.tilt_eth_lead30_scale_bps, -1.0, 1.0)
            + p.tilt_basis_weight * _clamp(basis_bps / p.tilt_basis_scale_bps, -1.0, 1.0)
            + p.tilt_1h_spot_weight * _clamp(r1h_up_bps / p.tilt_1h_spot_scale_bps, -1.0, 1.0)
        )
        delta_dn = -delta_up

        p_model_up = _clamp(p_fair_up + delta_up, 0.01, 0.99)
        p_model_dn = _clamp(p_fair_dn + delta_dn, 0.01, 0.99)

        fv = MultiHorizonFairValue(
            p_fair_up=p_fair_up,
            p_model_up=p_model_up,
            p_model_dn=p_model_dn,
            delta_p_up=delta_up,
            delta_p_dn=delta_dn,
            eth_lead_up_bps=eth_lead_up_bps,
            basis_bps=basis_bps,
            r1h_up_bps=r1h_up_bps,
            sigma_1m_bps=sigma_1m_bps,
            vol_source=vol_src,
            tau_min=tau_min,
            z_up=z_up,
        )
        self.last_p_twap_bs_up = p_fair_up
        self._last_fv = fv
        return fv

    # ------------------------------------------------------------------
    # Spot, Timer, Order Lifecycle & Book Evaluation
    # ------------------------------------------------------------------

    def on_spot_tick(
        self,
        spot_price: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
        *,
        volume: float = 0.0,
        taker_buy_base: float = 0.0,
    ) -> list[_sm.Action]:
        """Ingest causal spot tick. ALWAYS returns ``[]`` (zero Binance micro-cancels)."""
        _ = (book_up, book_dn)
        if not math.isfinite(spot_price) or spot_price <= 0.0 or ts_ns <= 0:
            return []
        self._monotonic_ts(ts_ns)
        self.tracker.on_spot_tick(
            spot_price,
            ts_ns,
            volume=volume,
            taker_buy_base=taker_buy_base,
        )
        if ts_ns >= self._last_spot_ts_ns:
            self._last_spot_px = float(spot_price)
            self._last_spot_ts_ns = ts_ns

        hour_ns = 3600 * NS_PER_SEC
        hour_start_ns = (ts_ns // hour_ns) * hour_ns
        if hour_start_ns not in self._hour_opens and (ts_ns - hour_start_ns) <= 5 * NS_PER_SEC:
            self._hour_opens[hour_start_ns] = float(spot_price)
            if len(self._hour_opens) > 24:
                for old_k in sorted(self._hour_opens)[:-24]:
                    self._hour_opens.pop(old_k, None)

        if not self._spot_hist or ts_ns >= self._spot_hist[-1][0]:
            self._spot_hist.append((ts_ns, float(spot_price)))
        cutoff = ts_ns - self._spot_hist_max_ns
        while self._spot_hist and self._spot_hist[0][0] < cutoff:
            self._spot_hist.popleft()

        self._refresh_exact_spot_open(ts_ns)
        if (
            self.spot_open is None
            and self.params.twap_open_sec <= 0.0
            and self.window_start_ns <= ts_ns <= self.window_start_ns + 5 * NS_PER_SEC
        ):
            self.spot_open = float(spot_price)
        return []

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
        super().on_fill(
            outcome=outcome,
            qty=qty,
            price=price,
            is_taker=is_taker,
            ts_ns=ts_ns,
            fee=fee,
            client_order_id=client_order_id,
            intent=intent,
            order_closed=order_closed,
        )
        self._window_cost_usdc += qty * price + max(0.0, float(fee))
        if self._first_entry_side is None:
            self._first_entry_side = outcome
        if self._first_fill_ask is None:
            self._first_fill_ask = float(price)

    def on_book_update(
        self,
        ts_ns: int,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        *,
        cross_asset: CrossAssetSnapshot | float | None = None,
    ) -> list[_sm.Action]:
        """Evaluate hygiene, fair value, multi-horizon tilts, and Kelly FAK entry."""
        p = self.params
        ok, acts = self._common_entry_gates(
            ts_ns,
            book_up,
            book_dn,
            max_entries_per_window=p.max_entries_per_window,
            taker_inflight_timeout_ns=int(p.taker_inflight_timeout_sec * NS_PER_SEC),
            require_both_books=True,
        )
        ts_ns = self._now_ns

        # Validate finite prices before recording book updates
        u_finite = (
            math.isfinite(book_up.bid)
            and math.isfinite(book_up.ask)
            and 0.0 < book_up.bid < book_up.ask < 1.0
        )
        d_finite = (
            math.isfinite(book_dn.bid)
            and math.isfinite(book_dn.ask)
            and 0.0 < book_dn.bid < book_dn.ask < 1.0
        )
        if u_finite and d_finite and ts_ns >= self.window_start_ns:
            cur_book = (
                round(book_up.bid, 4),
                round(book_up.ask, 4),
                round(book_dn.bid, 4),
                round(book_dn.ask, 4),
            )
            if cur_book[1] < self._min_up_ask:
                self._min_up_ask = cur_book[1]
            if cur_book[1] > self._max_up_ask:
                self._max_up_ask = cur_book[1]
            if cur_book[3] < self._min_dn_ask:
                self._min_dn_ask = cur_book[3]
            if cur_book[3] > self._max_dn_ask:
                self._max_dn_ask = cur_book[3]
            if self._last_book_tuple is None or cur_book != self._last_book_tuple:
                self._book_update_count += 1
                self._last_book_tuple = cur_book
                self._last_book_change_ns = ts_ns

        self._refresh_exact_spot_open(ts_ns)
        if not ok:
            return acts
        if not (u_finite and d_finite):
            self.record_blocked("invalid_book")
            return acts

        # 1. Time window gate
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        dur = self.duration_sec
        if t_rel < p.entry_start_sec - 1e-9:
            self.record_blocked("pre_open")
            return acts
        if t_rel > dur - p.entry_cutoff_sec + 1e-9:
            self.record_blocked("entry_cutoff")
            return acts

        # 2. Stale / frozen-book guard
        if self._book_update_count < p.min_book_updates_before_entry:
            self.record_blocked("stale_frozen_book")
            return acts
        frozen_limit_ns = int(p.max_book_frozen_sec * NS_PER_SEC)
        if self._last_book_change_ns <= 0 or (ts_ns - self._last_book_change_ns) > frozen_limit_ns:
            self.record_blocked("stale_frozen_book")
            return acts
        if p.min_observed_ask_range > 0.0:
            up_range = max(0.0, self._max_up_ask - self._min_up_ask)
            dn_range = max(0.0, self._max_dn_ask - self._min_dn_ask)
            if max(up_range, dn_range) < p.min_observed_ask_range - 1e-9:
                self.record_blocked("stale_frozen_book")
                return acts

        # 3. Spread & complement ask-sum hygiene
        if (book_up.ask - book_up.bid) > p.max_book_spread + 1e-9 or (
            book_dn.ask - book_dn.bid
        ) > p.max_book_spread + 1e-9:
            self.record_blocked("wide_spread")
            return acts
        ask_sum = book_up.ask + book_dn.ask
        if (
            ask_sum < p.min_complement_ask_sum - 1e-9
            or ask_sum > p.max_complement_ask_sum + 1e-9
        ):
            self.record_blocked("complement_desync")
            return acts

        # 4. Spot freshness & causal spot_open anchor
        spot_px = self.tracker.last_spot_price
        spot_ts = self.tracker.last_spot_ts_ns
        if self._last_spot_px is not None and self._last_spot_ts_ns > spot_ts:
            spot_px = self._last_spot_px
            spot_ts = self._last_spot_ts_ns
        if spot_px is None or spot_px <= 0.0 or spot_ts <= 0:
            self.record_blocked("no_spot_tick")
            return acts
        if (ts_ns - spot_ts) > int(_SPOT_STALE_SEC * NS_PER_SEC):
            self.record_blocked("spot_stale")
            return acts
        if self.spot_open is None or self.spot_open <= 0.0:
            self.record_blocked("spot_open_missing")
            return acts

        # 5. Fair value + bounded multi-horizon directional tilt
        fv = self._compute_fair_value(ts_ns, spot_px, cross_asset=cross_asset)

        # 6. Tranche-1 vs Optional Tranche-2 selection
        dust_floor = max(p.min_fill_price, _HARD_DUST_FLOOR)
        selected_side: _sm.Outcome | None = None
        selected_book: _sm.BookTop | None = None
        selected_edge = -1.0
        selected_p_for_limit = 0.0

        if self.entries_count == 0:
            fail_reason: str | None = None
            for side, sb, p_model_s in (
                ("Up", book_up, fv.p_model_up),
                ("Down", book_dn, fv.p_model_dn),
            ):
                if sb.ask < dust_floor - 1e-9:
                    fail_reason = fail_reason or "dust_ask"
                    continue
                if sb.ask > p.max_fill_price + 1e-9:
                    fail_reason = fail_reason or "price_out_of_band"
                    continue
                if not (p.entry_min_price - 1e-9 <= sb.ask <= p.entry_max_price + 1e-9):
                    fail_reason = fail_reason or "price_out_of_band"
                    continue
                if (
                    p.early_fav_cutoff_sec > 0.0
                    and t_rel < p.early_fav_cutoff_sec - 1e-9
                    and sb.ask > p.early_fav_max_price + 1e-9
                ):
                    fail_reason = fail_reason or "early_fav_cap"
                    continue
                c_eff = effective_taker_price(sb.ask, p.taker_fee_theta)
                edge = p_model_s - c_eff
                if edge < p.min_taker_ev - 1e-9:
                    fail_reason = "insufficient_ev"
                    continue
                if edge > selected_edge:
                    selected_edge = edge
                    selected_side = side
                    selected_book = sb
                    selected_p_for_limit = p_model_s
            if selected_side is None or selected_book is None:
                self.record_blocked(fail_reason or "price_out_of_band")
                return acts
        else:
            if self._first_entry_side is None or self._first_fill_ask is None:
                self.record_blocked("scale_state_missing")
                return acts
            side = self._first_entry_side
            sb = book_up if side == "Up" else book_dn
            if sb.ask < dust_floor - 1e-9:
                self.record_blocked("dust_ask")
                return acts
            if sb.ask > p.max_fill_price + 1e-9:
                self.record_blocked("scale_price_out_of_band")
                return acts
            if sb.ask > self._first_fill_ask - p.scale_min_drop + 1e-9:
                self.record_blocked("scale_drop_insufficient")
                return acts
            if not (p.scale_min_price - 1e-9 <= sb.ask <= p.scale_max_price + 1e-9):
                self.record_blocked("scale_price_out_of_band")
                return acts

            r10_up = self._causal_impulse_up_bps(ts_ns, spot_px)
            sgn = 1.0 if side == "Up" else -1.0
            if r10_up is None or (sgn * r10_up) < p.scale_min_impulse_bps - 1e-9:
                self.record_blocked("scale_impulse_insufficient")
                return acts

            p_fair_s = fv.p_fair_up if side == "Up" else (1.0 - fv.p_fair_up)
            c_eff = effective_taker_price(sb.ask, p.taker_fee_theta)
            edge = p_fair_s - c_eff
            if edge < p.scale_min_ev - 1e-9:
                self.record_blocked("scale_insufficient_ev")
                return acts

            selected_side = side
            selected_book = sb
            selected_edge = edge
            selected_p_for_limit = p_fair_s

        # 7. Pre-submit L1 depth check
        if selected_book.ask_size > 0.0 and selected_book.ask_size < p.min_order_shares - 1e-9:
            self.record_blocked("insufficient_l1_depth", mechanism=True)
            return acts

        # 8. Dynamic EV-capped FAK limit price
        slip = min(p.taker_slip_cap, p.slip_ev_fraction * max(0.0, selected_edge))
        max_price = compute_ev_capped_taker_limit(
            best_ask=selected_book.ask,
            fair_prob=selected_p_for_limit,
            min_ev=p.min_post_slip_ev,
            slip_cap=slip,
            max_price=p.max_fill_price,
            taker_fee_theta=p.taker_fee_theta,
        )
        if max_price <= 0.0 or max_price < dust_floor - 1e-9:
            self.record_blocked("limit_ev_cap")
            return acts

        # 9. Calibrated fractional Kelly sizing with CPPI drawdown brake
        ask_sz = float(selected_book.ask_size) if selected_book.ask_size > 0.0 else None
        shares = compute_calibrated_kelly_shares(
            equity_usdc=self._equity_usdc,
            free_usdc=self._free_usdc,
            peak_equity_usdc=self._peak_equity_usdc,
            ask=selected_book.ask,
            ask_size=ask_sz,
            p_model=selected_p_for_limit,
            taker_fee_theta=p.taker_fee_theta,
            kelly_fraction=p.kelly_fraction,
            edge_shrink=p.edge_shrink,
            edge_cap=p.edge_cap,
            max_single_risk_pct=p.max_single_risk_pct,
            free_reserve_pct=p.free_reserve_pct,
            min_order_shares=p.min_order_shares,
            max_order_shares=p.max_order_shares,
            cppi_enabled=p.cppi_enabled,
        )
        if shares < p.min_order_shares - 1e-9:
            self.record_blocked("kelly_zero_size")
            return acts

        self.effective_order_size = shares
        self.phase = _sm.WindowPhase.BUILDING
        self.last_entry_reason = "tranche_1" if self.entries_count == 0 else "tranche_2"
        return acts + [
            _sm.PlaceTakerBuy(
                outcome=selected_side,
                shares=shares,
                max_price=max_price,
                intent=_sm.OrderIntent.BUILD,
            )
        ]

    # ------------------------------------------------------------------
    # Telemetry Snapshots
    # ------------------------------------------------------------------

    def pricing_snapshot(self) -> dict[str, Any]:
        fv = self._last_fv
        snap = super().pricing_snapshot()
        snap.update(
            {
                "sigma_1m_bps": None if fv is None else round(fv.sigma_1m_bps, 4),
                "vol_source": None if fv is None else fv.vol_source,
                "p_fair_up": None if fv is None else round(fv.p_fair_up, 4),
                "p_model_up": None if fv is None else round(fv.p_model_up, 4),
                "p_model_dn": None if fv is None else round(fv.p_model_dn, 4),
                "delta_p_up": None if fv is None else round(fv.delta_p_up, 4),
                "eth_lead_up_bps": None if fv is None else round(fv.eth_lead_up_bps, 4),
                "basis_bps": None if fv is None else round(fv.basis_bps, 4),
                "r1h_up_bps": None if fv is None else round(fv.r1h_up_bps, 4),
                "equity_usdc": round(self._equity_usdc, 4),
                "free_usdc": round(self._free_usdc, 4),
                "peak_equity_usdc": round(self._peak_equity_usdc, 4),
                "first_entry_side": self._first_entry_side,
                "first_fill_ask": self._first_fill_ask,
                "last_entry_reason": self.last_entry_reason,
                "observed_ask_range": round(self._observed_ask_range(), 4),
            }
        )
        return snap

    def _observed_ask_range(self) -> float:
        up_rng = (
            self._max_up_ask - self._min_up_ask
            if math.isfinite(self._min_up_ask) and math.isfinite(self._max_up_ask)
            else 0.0
        )
        dn_rng = (
            self._max_dn_ask - self._min_dn_ask
            if math.isfinite(self._min_dn_ask) and math.isfinite(self._max_dn_ask)
            else 0.0
        )
        return max(0.0, up_rng, dn_rng)

    status_snapshot = pricing_snapshot

    def get_metrics(self) -> dict[str, Any]:
        metrics = super().get_metrics()
        metrics.update(
            {
                "window_cost_usdc": self._window_cost_usdc,
                "equity_usdc": self._equity_usdc,
                "free_usdc": self._free_usdc,
                "peak_equity_usdc": self._peak_equity_usdc,
                "first_entry_side": self._first_entry_side,
                "first_fill_ask": self._first_fill_ask,
                "last_entry_reason": self.last_entry_reason,
                "book_update_count": self._book_update_count,
                "observed_ask_range": round(self._observed_ask_range(), 4),
            }
        )
        return metrics


__all__ = [
    "MultiHorizon15mParams",
    "MultiHorizon15mStateMachine",
    "MultiHorizonFairValue",
]
