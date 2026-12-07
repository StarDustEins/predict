"""Strictly causal Pre-Open 60s TWAP Semi-Lock analyzer and shadow Maker+Merge simulator.

Implements Module B research & telemetry primitives for Polymarket BTC 5m/15m contracts
whose opening benchmark ``K`` is the ``[T0 - 60s, T0]`` Chainlink 60s TWAP:

1. ``PreOpenTwapSemiLockAnalyzer``:
   - Maintains strictly causal pre-open running TWAP ``S_pre`` over ``[T0 - 60s, t]``.
   - Computes semi-lock deviation ``delta_bps = (S_t - S_pre) / S_t * 1e4``,
     locked fraction ``f_lock = (60 + t_rel) / 60`` (clamped to ``[0, 1]``),
     exact pre-open 60s-TWAP effective variance horizon
     ``eff_tau = D - (W / 3) * (1 + f_lock**3)``, and implied ``T0`` head-start
     probability ``P_0`` via ``binary_fair_prob_up``.
   - Emits structured multi-checkpoint probe records at
     ``t_rel in {-45s, -30s, -15s, -5s, 0s}`` compatible with ``paper.py``'s
     ``drain_probes()`` telemetry interface.

2. ``ShadowPreOpenMakerMergeSim``:
   - Strictly causal shadow simulator for Module B: Post-Only Maker on the favored side
     when ``|delta_bps| >= delta_bps_thresh``, instant Cancel-on-Fade when
     ``|delta_bps| < cancel_delta_bps_thresh`` (or direction flips), realistic
     order-entry and cancel-in-flight latency modeling (capturing adverse in-flight fills),
     and optional mid-window Maker/Taker opponent hedge + ``MERGE`` when combined cost
     is strictly ``< merge_max_combined_cost`` (default ``0.98``).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm.pricing import (
    RollingSubsampledVolEstimator,
    SpotTwapTracker,
    VolEstimator,
    binary_fair_prob_up,
    effective_taker_price,
    round_down_tick,
)
from poly_mm.state_machine import BookTop, Outcome

_TICK = 0.01
_DUST = 1e-6

DEFAULT_CHECKPOINTS_SEC: tuple[float, ...] = (-45.0, -30.0, -15.0, -5.0, 0.0)


def _checkpoint_tag(cp_sec: float) -> str:
    """Format a deterministic telemetry tag for a pre-open checkpoint."""
    rounded = int(round(cp_sec))
    if rounded < 0:
        return f"twap_m{abs(rounded)}s"
    if rounded == 0:
        return "twap_0s"
    return f"twap_p{rounded}s"


def preopen_twap_locked_fraction(
    t_rel_sec: float,
    twap_window_sec: float = 60.0,
) -> float:
    """Locked fraction ``f_lock = (W + t_rel) / W`` of the opening TWAP, clamped to ``[0, 1]``."""
    if twap_window_sec <= 0.0:
        return 1.0 if t_rel_sec >= 0.0 else 0.0
    return max(0.0, min(1.0, (twap_window_sec + t_rel_sec) / twap_window_sec))


def preopen_twap_eff_tau_sec(
    t_rel_sec: float,
    duration_sec: float = 300.0,
    twap_window_sec: float = 60.0,
) -> float:
    """Exact Brownian variance horizon (in seconds) of ``TWAP_end - K_open`` at ``t_rel <= 0``.

    For a contract of duration ``D`` settling on the difference between final ``W``-second
    TWAP ``[T0 + D - W, T0 + D]`` and opening ``W``-second TWAP ``[T0 - W, T0]``:

    .. math::
        \\tau_{\\text{eff}}(t_{\\text{rel}})
        = (D - W) + \\frac{W}{3} + \\frac{W}{3}(1 - f_{\\text{lock}}^3)
        = D - \\frac{W}{3}(1 + f_{\\text{lock}}^3)

    Boundary identities (for ``D = 300s, W = 60s``):
    - ``t_rel <= -60s`` (``f_lock = 0``): ``eff_tau = 280.0s`` (``D - W/3``).
    - ``t_rel = -30s`` (``f_lock = 0.5``): ``eff_tau = 277.5s``.
    - ``t_rel = 0s`` (``f_lock = 1``): ``eff_tau = 260.0s`` (``D - 2W/3``), matching
      ``poly_mm.pricing.binary_fair_prob_up`` seamlessly at window open.
    """
    if duration_sec <= 0.0:
        return 1.0
    if twap_window_sec <= 0.0:
        return max(1.0, duration_sec)
    w = min(twap_window_sec, duration_sec)
    f_lock = preopen_twap_locked_fraction(t_rel_sec, twap_window_sec)
    return max(1.0, duration_sec - (w / 3.0) * (1.0 + f_lock * f_lock * f_lock))


def preopen_twap_fair_prob_up(
    spot: float,
    s_pre: float,
    t_rel_sec: float,
    sigma_1s: float,
    *,
    duration_sec: float = 300.0,
    twap_window_sec: float = 60.0,
) -> float:
    """Implied ``T0`` head-start fair probability ``P_0 = P(TWAP_end >= K_open | F_t)``.

    Uses the conditional expected opening strike ``K_hat = f_lock * S_pre + (1 - f_lock) * S_t``
    and exact pre-open TWAP variance horizon ``eff_tau``, evaluated directly through
    ``poly_mm.pricing.binary_fair_prob_up``.
    """
    if spot <= 0.0 or s_pre <= 0.0:
        return 0.5
    f_lock = preopen_twap_locked_fraction(t_rel_sec, twap_window_sec)
    if f_lock <= 0.0:
        return 0.5
    expected_open_strike = f_lock * s_pre + (1.0 - f_lock) * spot
    if expected_open_strike <= 0.0:
        return 0.5
    eff_tau = preopen_twap_eff_tau_sec(
        t_rel_sec,
        duration_sec=duration_sec,
        twap_window_sec=twap_window_sec,
    )
    if twap_window_sec > 0.0:
        tau_arg = eff_tau + (2.0 / 3.0) * twap_window_sec
        if tau_arg >= twap_window_sec:
            return binary_fair_prob_up(
                spot=spot,
                spot_open=expected_open_strike,
                tau_sec=tau_arg,
                sigma_1s=sigma_1s,
                twap_window_sec=twap_window_sec,
            )
    return binary_fair_prob_up(
        spot=spot,
        spot_open=expected_open_strike,
        tau_sec=eff_tau,
        sigma_1s=sigma_1s,
        twap_window_sec=0.0,
    )


def _post_only_bid(book: BookTop, offset_ticks: int = 0) -> float | None:
    """Strict Post-Only Maker bid price (never crosses ``best_ask``)."""
    if book.bid <= 0.0 or book.ask <= _TICK:
        return None
    bid_ticks = math.floor(book.bid / _TICK + 1e-9) - max(0, offset_ticks)
    ask_cap_ticks = math.floor((book.ask - _TICK) / _TICK + 1e-9)
    tk = min(bid_ticks, ask_cap_ticks)
    if tk < 1:
        return None
    return round(tk * _TICK, 4)


def _clean_mid(book: BookTop) -> float | None:
    if 0.0 < book.bid < book.ask < 1.0:
        return 0.5 * (book.bid + book.ask)
    return None


@dataclass(frozen=True, slots=True)
class PreOpenTwapSnapshot:
    """Point-in-time strictly causal state of the opening 60s TWAP semi-lock."""

    condition_id: str
    window_start_sec: int
    ts_ns: int
    t_rel: float
    spot_mid: float
    s_pre: float
    expected_open_strike: float
    delta_bps: float
    f_lock: float
    head_start_eff_bps: float
    sigma_1m_bps: float
    eff_tau_sec: float
    p0_up: float
    fav_side: Outcome | None
    twap_covered_sec: float
    twap_sample_count: int


@dataclass(frozen=True, slots=True)
class PreOpenTwapProbeRecord:
    """Structured multi-checkpoint telemetry record at ``t_rel in {-45, -30, -15, -5, 0}s``."""

    tag: str
    checkpoint_sec: float
    condition_id: str
    window_start_sec: int
    t_rel: float
    spot_mid: float
    s_pre: float
    expected_open_strike: float
    delta_bps: float
    f_lock: float
    head_start_eff_bps: float
    sigma_1m_bps: float
    eff_tau_sec: float
    p0_up: float
    fav_side: Outcome | None
    up_bid: float | None
    up_ask: float | None
    up_mid: float | None
    up_bid_sz: float | None
    up_ask_sz: float | None
    dn_bid: float | None
    dn_ask: float | None
    dn_mid: float | None
    dn_bid_sz: float | None
    dn_ask_sz: float | None
    clob_mispricing_c: float | None
    fav_ask_edge_c: float | None
    twap_covered_sec: float
    twap_sample_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize into compact JSON-ready telemetry dict for ``paper.py`` logs."""
        raw = asdict(self)
        for key in (
            "t_rel",
            "delta_bps",
            "head_start_eff_bps",
            "sigma_1m_bps",
            "eff_tau_sec",
            "twap_covered_sec",
        ):
            if raw[key] is not None:
                raw[key] = round(float(raw[key]), 3)
        for key in ("f_lock", "p0_up", "up_bid", "up_ask", "up_mid", "dn_bid", "dn_ask", "dn_mid"):
            if raw[key] is not None:
                raw[key] = round(float(raw[key]), 4)
        for key in ("clob_mispricing_c", "fav_ask_edge_c"):
            if raw[key] is not None:
                raw[key] = round(float(raw[key]), 2)
        return raw


class PreOpenTwapSemiLockAnalyzer:
    """Strictly causal analyzer for the pre-open ``[T0 - 60s, T0]`` TWAP semi-lock.

    Ingests causal spot ticks via ``on_spot_tick()`` and Polymarket L1 book snapshots
    via ``on_book_update()`` (or combined ``observe()``), maintains running ``S_pre``
    without lookahead, locks ``K_60s`` at ``T0``, and emits structured checkpoint probes
    at ``{-45s, -30s, -15s, -5s, 0s}``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        *,
        twap_window_sec: float = 60.0,
        default_sigma_1m_bps: float = 18.0,
        checkpoints_sec: tuple[float, ...] = DEFAULT_CHECKPOINTS_SEC,
        checkpoint_max_lag_sec: float = 5.0,
        vol_estimator: VolEstimator | None = None,
        bucket_ms: int = 200,
    ) -> None:
        if window_end_ns <= window_start_ns:
            raise ValueError("window_end_ns must exceed window_start_ns")
        if twap_window_sec <= 0.0:
            raise ValueError("twap_window_sec must be positive")

        self.condition_id = condition_id
        self.window_start_ns = int(window_start_ns)
        self.window_end_ns = int(window_end_ns)
        self.twap_window_sec = float(twap_window_sec)
        self.duration_sec = (self.window_end_ns - self.window_start_ns) / 1e9
        self.checkpoints_sec = tuple(sorted(float(c) for c in checkpoints_sec))
        self.checkpoint_max_lag_sec = max(0.0, float(checkpoint_max_lag_sec))

        self._pre_start_ms = (self.window_start_ns // 1_000_000) - int(
            round(self.twap_window_sec * 1000.0)
        )
        self._window_start_ms = self.window_start_ns // 1_000_000

        # Retain slightly more than twap_window_sec so [T0 - W, T0] is always intact
        self._twap_tracker = SpotTwapTracker(
            window_sec=self.twap_window_sec + 30.0,
            bucket_ms=bucket_ms,
        )
        self._vol: VolEstimator = (
            vol_estimator
            if vol_estimator is not None
            else RollingSubsampledVolEstimator(
                default_sigma_1m_bps=default_sigma_1m_bps,
                iv_scale=1.0,
            )
        )
        self._owns_vol = vol_estimator is None

        self._last_spot_ts_ns: int | None = None
        self._last_spot_mid: float | None = None
        self._last_book_up: BookTop | None = None
        self._last_book_dn: BookTop | None = None
        self._pre_sample_count: int = 0

        # Frozen at T0 (strictly causal: computed only from ticks <= T0)
        self._locked_k_60s: float | None = None
        self._locked_spot_t0: float | None = None
        self._locked_covered_sec: float = 0.0

        self._emitted_checkpoints: set[float] = set()
        self.pending_probes: list[dict[str, Any]] = []
        self.probe_history: list[PreOpenTwapProbeRecord] = []

    @property
    def opening_twap_k(self) -> float | None:
        """Frozen opening 60s TWAP benchmark ``K`` once ``t_rel >= 0``."""
        return self._locked_k_60s

    @property
    def spot_at_open(self) -> float | None:
        """Causal spot mid at window open ``T0``."""
        return self._locked_spot_t0

    @property
    def delta_t0_bps(self) -> float | None:
        """Causal ``(S_T0 - K_60s) / S_T0 * 1e4`` head-start locked at ``T0``."""
        if self._locked_k_60s is None or self._locked_spot_t0 is None or self._locked_spot_t0 <= 0:
            return None
        return ((self._locked_spot_t0 - self._locked_k_60s) / self._locked_spot_t0) * 1e4

    @property
    def head_start_t0_bps(self) -> float | None:
        """Causal ``(S_T0 - K_60s) / K_60s * 1e4`` head-start relative to strike ``K_60s``."""
        if self._locked_k_60s is None or self._locked_spot_t0 is None or self._locked_k_60s <= 0:
            return None
        return ((self._locked_spot_t0 - self._locked_k_60s) / self._locked_k_60s) * 1e4

    def _compute_s_pre(self, ts_ms: int) -> tuple[float | None, float]:
        """Compute strictly causal running pre-open TWAP ``(s_pre, covered_sec)``."""
        if self._locked_k_60s is not None and ts_ms >= self._window_start_ms:
            return self._locked_k_60s, self._locked_covered_sec

        end_ms = min(ts_ms, self._window_start_ms)
        if end_ms < self._pre_start_ms:
            return None, 0.0
        wsum, cov = self._twap_tracker.interval_stats(self._pre_start_ms, end_ms)
        if cov > 0.0:
            return wsum / cov, cov
        # Exact boundary tick at T0 - W before a non-zero dt has elapsed
        if self._last_spot_mid is not None and self._last_spot_ts_ns is not None:
            if (self._last_spot_ts_ns // 1_000_000) <= end_ms:
                return self._last_spot_mid, 0.0
        return None, 0.0

    def _freeze_open_if_ready(self, ts_ns: int) -> None:
        if self._locked_k_60s is not None or ts_ns < self.window_start_ns:
            return
        k_val, cov = self._compute_s_pre(self._window_start_ms)
        if k_val is not None:
            self._locked_k_60s = k_val
            self._locked_covered_sec = cov
        if self._last_spot_mid is not None:
            self._locked_spot_t0 = self._last_spot_mid

    def on_spot_tick(self, spot_mid: float, ts_ns: int) -> PreOpenTwapSnapshot | None:
        """Ingest a strictly causal spot mid price tick and return the updated snapshot."""
        if spot_mid <= 0.0:
            return None
        if self._last_spot_ts_ns is not None and ts_ns < self._last_spot_ts_ns:
            return None

        ts_ms = ts_ns // 1_000_000
        # Only feed pre-open / open window ticks into the opening TWAP tracker before locking
        if ts_ns <= self.window_start_ns:
            self._twap_tracker.update(spot_mid, ts_ms)
            if ts_ms >= self._pre_start_ms:
                self._pre_sample_count += 1
        elif self._locked_k_60s is None:
            # First tick after T0: carry forward the pre-T0 price up to T0 (strictly causal)
            self._freeze_open_if_ready(ts_ns)

        self._last_spot_ts_ns = ts_ns
        self._last_spot_mid = float(spot_mid)
        if self._owns_vol:
            self._vol.update(spot_mid, ts_ms)

        if ts_ns >= self.window_start_ns and self._locked_k_60s is None:
            self._freeze_open_if_ready(ts_ns)

        return self.snapshot(ts_ns)

    def on_book_update(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
    ) -> list[PreOpenTwapProbeRecord]:
        """Update latest CLOB L1 quotes and fire any newly reached pre-open checkpoints."""
        self._last_book_up = book_up
        self._last_book_dn = book_dn
        if ts_ns >= self.window_start_ns and self._locked_k_60s is None:
            self._freeze_open_if_ready(ts_ns)
        return self._check_checkpoints(ts_ns, book_up, book_dn)

    def observe(
        self,
        ts_ns: int,
        spot_mid: float | None,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> tuple[PreOpenTwapSnapshot | None, list[PreOpenTwapProbeRecord]]:
        """Combined causal update for spot tick and optional L1 orderbook."""
        snap: PreOpenTwapSnapshot | None = None
        if spot_mid is not None and spot_mid > 0.0:
            snap = self.on_spot_tick(spot_mid, ts_ns)
        else:
            snap = self.snapshot(ts_ns)
        if book_up is not None and book_dn is not None:
            emitted = self.on_book_update(ts_ns, book_up, book_dn)
        else:
            emitted = self._check_checkpoints(ts_ns, self._last_book_up, self._last_book_dn)
        return snap, emitted

    def snapshot(self, ts_ns: int) -> PreOpenTwapSnapshot | None:
        """Compute current strictly causal pre-open TWAP semi-lock state at ``ts_ns``."""
        if self._last_spot_mid is None or self._last_spot_ts_ns is None:
            return None
        if ts_ns < self._last_spot_ts_ns:
            return None

        t_rel = (ts_ns - self.window_start_ns) / 1e9
        ts_ms = ts_ns // 1_000_000
        spot = self._last_spot_mid
        s_pre, covered_sec = self._compute_s_pre(ts_ms)
        if s_pre is None or s_pre <= 0.0:
            return None

        f_lock = preopen_twap_locked_fraction(t_rel, self.twap_window_sec)
        expected_open_strike = f_lock * s_pre + (1.0 - f_lock) * spot
        delta_bps = ((spot - s_pre) / spot) * 1e4
        head_start_eff_bps = f_lock * delta_bps
        eff_tau = preopen_twap_eff_tau_sec(
            t_rel,
            duration_sec=self.duration_sec,
            twap_window_sec=self.twap_window_sec,
        )
        sigma_1s = self._vol.sigma_1s
        p0_up = preopen_twap_fair_prob_up(
            spot=spot,
            s_pre=s_pre,
            t_rel_sec=t_rel,
            sigma_1s=sigma_1s,
            duration_sec=self.duration_sec,
            twap_window_sec=self.twap_window_sec,
        )
        fav_side: Outcome | None
        if delta_bps > 1e-9:
            fav_side = "Up"
        elif delta_bps < -1e-9:
            fav_side = "Down"
        else:
            fav_side = None

        return PreOpenTwapSnapshot(
            condition_id=self.condition_id,
            window_start_sec=self.window_start_ns // 1_000_000_000,
            ts_ns=ts_ns,
            t_rel=t_rel,
            spot_mid=spot,
            s_pre=s_pre,
            expected_open_strike=expected_open_strike,
            delta_bps=delta_bps,
            f_lock=f_lock,
            head_start_eff_bps=head_start_eff_bps,
            sigma_1m_bps=self._vol.sigma_1m_bps,
            eff_tau_sec=eff_tau,
            p0_up=p0_up,
            fav_side=fav_side,
            twap_covered_sec=covered_sec,
            twap_sample_count=self._pre_sample_count,
        )

    def _check_checkpoints(
        self,
        ts_ns: int,
        book_up: BookTop | None,
        book_dn: BookTop | None,
    ) -> list[PreOpenTwapProbeRecord]:
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        emitted: list[PreOpenTwapProbeRecord] = []
        snap: PreOpenTwapSnapshot | None = None

        for cp in self.checkpoints_sec:
            if cp in self._emitted_checkpoints:
                continue
            if t_rel < cp - 1e-9:
                continue
            if t_rel > cp + self.checkpoint_max_lag_sec + 1e-9:
                # Missed checkpoint window cleanly (never backfill stale late observations)
                self._emitted_checkpoints.add(cp)
                continue
            if snap is None:
                snap = self.snapshot(ts_ns)
            if snap is None:
                continue

            self._emitted_checkpoints.add(cp)
            up_mid = _clean_mid(book_up) if book_up is not None else None
            dn_mid = _clean_mid(book_dn) if book_dn is not None else None
            mispricing_c = (
                (snap.p0_up - up_mid) * 100.0 if up_mid is not None else None
            )
            fav_ask_edge_c: float | None = None
            if snap.fav_side == "Up" and book_up is not None and 0.0 < book_up.ask < 1.0:
                fav_ask_edge_c = (snap.p0_up - book_up.ask) * 100.0
            elif snap.fav_side == "Down" and book_dn is not None and 0.0 < book_dn.ask < 1.0:
                fav_ask_edge_c = ((1.0 - snap.p0_up) - book_dn.ask) * 100.0

            rec = PreOpenTwapProbeRecord(
                tag=_checkpoint_tag(cp),
                checkpoint_sec=cp,
                condition_id=snap.condition_id,
                window_start_sec=snap.window_start_sec,
                t_rel=snap.t_rel,
                spot_mid=snap.spot_mid,
                s_pre=snap.s_pre,
                expected_open_strike=snap.expected_open_strike,
                delta_bps=snap.delta_bps,
                f_lock=snap.f_lock,
                head_start_eff_bps=snap.head_start_eff_bps,
                sigma_1m_bps=snap.sigma_1m_bps,
                eff_tau_sec=snap.eff_tau_sec,
                p0_up=snap.p0_up,
                fav_side=snap.fav_side,
                up_bid=book_up.bid if book_up is not None else None,
                up_ask=book_up.ask if book_up is not None else None,
                up_mid=up_mid,
                up_bid_sz=book_up.bid_size if book_up is not None else None,
                up_ask_sz=book_up.ask_size if book_up is not None else None,
                dn_bid=book_dn.bid if book_dn is not None else None,
                dn_ask=book_dn.ask if book_dn is not None else None,
                dn_mid=dn_mid,
                dn_bid_sz=book_dn.bid_size if book_dn is not None else None,
                dn_ask_sz=book_dn.ask_size if book_dn is not None else None,
                clob_mispricing_c=mispricing_c,
                fav_ask_edge_c=fav_ask_edge_c,
                twap_covered_sec=snap.twap_covered_sec,
                twap_sample_count=snap.twap_sample_count,
            )
            self.probe_history.append(rec)
            self.pending_probes.append(rec.to_dict())
            emitted.append(rec)

        return emitted

    def drain_probes(self) -> list[dict[str, Any]]:
        """Drain queued probe dicts (identical contract to ``PreOpenMr5mStateMachine``)."""
        out = list(self.pending_probes)
        self.pending_probes.clear()
        return out


class ShadowPreOpenMakerMergeParams(BaseModel):
    """Parameters for the Module B shadow Post-Only Maker + Cancel-on-Fade + Merge simulator."""

    model_config = ConfigDict(extra="forbid")

    entry_start_t_rel: float = Field(default=-45.0, lt=0.0)
    entry_end_t_rel: float = Field(default=-5.0, le=0.0)
    delta_bps_thresh: float = Field(default=5.0, ge=0.0)
    cancel_delta_bps_thresh: float = Field(default=2.0, ge=0.0)
    min_p0_edge_cents: float = Field(default=0.0, ge=-50.0, le=50.0)
    min_bid_price: float = Field(default=0.35, ge=0.01, le=0.98)
    max_bid_price: float = Field(default=0.65, ge=0.02, le=0.99)
    max_book_spread: float = Field(default=0.04, gt=0.0, le=1.0)
    bid_offset_ticks: int = Field(default=0, ge=0, le=10)
    requote_max_ticks: int = Field(default=1, ge=0, le=10)
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)
    merge_enabled: bool = True
    merge_max_combined_cost: float = Field(default=0.98, gt=0.50, le=1.0)
    merge_start_t_rel: float = Field(default=0.0, ge=-60.0)
    merge_cutoff_tau_sec: float = Field(default=30.0, ge=0.0)
    merge_hedge_mode: Literal["passive_rest", "touch_maker", "taker_merge"] = "passive_rest"
    entry_latency_sec: float = Field(default=0.0, ge=0.0)
    cancel_latency_sec: float = Field(default=0.0, ge=0.0)
    fill_mode: Literal["strict", "bid_clear"] = "strict"
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    maker_rebate_rate: float = Field(default=0.0, ge=0.0, le=0.05)

    @model_validator(mode="after")
    def _validate(self) -> ShadowPreOpenMakerMergeParams:
        if self.entry_start_t_rel > self.entry_end_t_rel:
            raise ValueError("entry_start_t_rel must be <= entry_end_t_rel")
        if self.cancel_delta_bps_thresh > self.delta_bps_thresh:
            raise ValueError("cancel_delta_bps_thresh must be <= delta_bps_thresh")
        if self.min_bid_price > self.max_bid_price:
            raise ValueError("min_bid_price must be <= max_bid_price")
        if self.order_size > self.max_net_shares:
            raise ValueError("order_size must be <= max_net_shares")
        return self


@dataclass(slots=True)
class _ShadowOrder:
    order_id: int
    outcome: Outcome
    price: float
    size: float
    intent: Literal["ENTRY", "MERGE_HEDGE"]
    submit_ns: int
    active_ns: int
    p0_fav_at_submit: float
    delta_bps_at_submit: float
    cancel_req_ns: int | None = None
    cancel_eff_ns: int | None = None
    cancel_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ShadowSimResult:
    """Settlement summary for a single window simulated by ``ShadowPreOpenMakerMergeSim``."""

    condition_id: str
    winner: Outcome
    entry_filled: bool
    entry_side: Outcome | None
    entry_price: float | None
    entry_t_rel: float | None
    entry_delta_bps: float | None
    entry_p0_fav: float | None
    entry_shares: float
    adverse_inflight_fills: int
    stale_quote_captures: int
    cancel_on_fade_count: int
    cancels_by_reason: dict[str, int]
    merged_shares: float
    merge_price_opp: float | None
    merge_combined_cost: float | None
    merge_t_rel: float | None
    merge_locked_pnl_usdc: float
    unhedged_pnl_usdc: float
    total_cost_usdc: float
    total_pnl_usdc: float
    roi_pct: float


class ShadowPreOpenMakerMergeSim:
    """Strictly causal shadow simulator for Module B (Pre-Open Maker + Cancel-on-Fade + Merge).

    Models exact order-arrival latency (``entry_latency_sec``) and cancel-in-flight latency
    (``cancel_latency_sec``): if a cancel-on-fade is in flight when the opposing book sweeps
    through the resting limit price, the fill STILL occurs and is logged as an
    ``adverse_inflight_fill``.
    """

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: ShadowPreOpenMakerMergeParams | None = None,
        *,
        analyzer: PreOpenTwapSemiLockAnalyzer | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = int(window_start_ns)
        self.window_end_ns = int(window_end_ns)
        self.params = params if params is not None else ShadowPreOpenMakerMergeParams()
        self.analyzer = (
            analyzer
            if analyzer is not None
            else PreOpenTwapSemiLockAnalyzer(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )
        )

        self._entry_lat_ns = int(round(self.params.entry_latency_sec * 1e9))
        self._cancel_lat_ns = int(round(self.params.cancel_latency_sec * 1e9))
        self._now_ns: int = 0
        self._next_oid: int = 1
        self._active_order: _ShadowOrder | None = None

        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.merge_locked_pnl_usdc: float = 0.0
        self.total_gross_cost_usdc: float = 0.0

        self.entry_filled: bool = False
        self.entry_side: Outcome | None = None
        self.entry_price: float | None = None
        self.entry_t_rel: float | None = None
        self.entry_delta_bps: float | None = None
        self.entry_p0_fav: float | None = None
        self.entry_shares: float = 0.0

        self.merge_price_opp: float | None = None
        self.merge_combined_cost: float | None = None
        self.merge_t_rel: float | None = None

        self.orders_submitted: int = 0
        self.adverse_inflight_fills: int = 0
        self.stale_quote_captures: int = 0
        self.cancel_on_fade_count: int = 0
        self.cancels_by_reason: dict[str, int] = {}

    @property
    def active_order(self) -> _ShadowOrder | None:
        return self._active_order

    @property
    def net_shares(self) -> float:
        return self.up_shares - self.dn_shares

    @property
    def abs_net(self) -> float:
        return abs(self.up_shares - self.dn_shares)

    @property
    def dominant_side(self) -> Outcome | None:
        if self.net_shares > _DUST:
            return "Up"
        if self.net_shares < -_DUST:
            return "Down"
        return None

    @property
    def dominant_vwap(self) -> float | None:
        dom = self.dominant_side
        if dom == "Up" and self.up_shares > _DUST:
            return self.up_cost / self.up_shares
        if dom == "Down" and self.dn_shares > _DUST:
            return self.dn_cost / self.dn_shares
        return None

    def drain_probes(self) -> list[dict[str, Any]]:
        """Drain checkpoint probes from the underlying ``PreOpenTwapSemiLockAnalyzer``."""
        return self.analyzer.drain_probes()

    def _request_cancel(self, ts_ns: int, reason: str) -> None:
        order = self._active_order
        if order is None or order.cancel_req_ns is not None:
            return
        self.cancels_by_reason[reason] = self.cancels_by_reason.get(reason, 0) + 1
        if reason == "cancel_on_fade":
            self.cancel_on_fade_count += 1
        if self._cancel_lat_ns <= 0:
            self._active_order = None
            return
        order.cancel_req_ns = ts_ns
        order.cancel_eff_ns = ts_ns + self._cancel_lat_ns
        order.cancel_reason = reason

    def _submit_maker(
        self,
        ts_ns: int,
        outcome: Outcome,
        price: float,
        size: float,
        intent: Literal["ENTRY", "MERGE_HEDGE"],
        p0_fav: float,
        delta_bps: float,
    ) -> None:
        if self._active_order is not None or size <= _DUST:
            return
        oid = self._next_oid
        self._next_oid += 1
        self.orders_submitted += 1
        self._active_order = _ShadowOrder(
            order_id=oid,
            outcome=outcome,
            price=round(price, 4),
            size=size,
            intent=intent,
            submit_ns=ts_ns,
            active_ns=ts_ns + self._entry_lat_ns,
            p0_fav_at_submit=p0_fav,
            delta_bps_at_submit=delta_bps,
        )

    def _book_fills_limit(self, book: BookTop, limit_price: float) -> bool:
        if book.ask > 0.0 and book.ask <= limit_price + 1e-9:
            return True
        if self.params.fill_mode == "bid_clear":
            if book.bid > 0.0 and book.bid < limit_price - 1e-9:
                return True
        return False

    def _execute_fill(
        self,
        ts_ns: int,
        outcome: Outcome,
        qty: float,
        price: float,
        *,
        is_taker: bool,
        intent: Literal["ENTRY", "MERGE_HEDGE"],
        was_inflight_cancel: bool,
        p0_fav_at_fill: float,
        delta_bps_at_fill: float,
    ) -> None:
        if qty <= _DUST:
            return
        if is_taker:
            eff_px = effective_taker_price(price, self.params.taker_fee_theta)
        else:
            eff_px = price * (1.0 - self.params.maker_rebate_rate)
        cost = qty * eff_px
        self.total_gross_cost_usdc += cost
        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += cost
        else:
            self.dn_shares += qty
            self.dn_cost += cost

        if was_inflight_cancel and intent == "ENTRY":
            self.adverse_inflight_fills += 1

        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if intent == "ENTRY":
            self.entry_filled = True
            self.entry_side = outcome
            self.entry_price = round(eff_px, 6)
            self.entry_t_rel = round(t_rel, 3)
            self.entry_delta_bps = round(delta_bps_at_fill, 3)
            self.entry_p0_fav = round(p0_fav_at_fill, 4)
            self.entry_shares += qty
            if p0_fav_at_fill - eff_px > 0.005:
                self.stale_quote_captures += 1
        elif intent == "MERGE_HEDGE":
            self._execute_virtual_merge(t_rel, opp_eff_px=eff_px)

    def _execute_virtual_merge(self, t_rel: float, *, opp_eff_px: float) -> None:
        matched = min(self.up_shares, self.dn_shares)
        if matched <= _DUST:
            return
        up_vwap = self.up_cost / self.up_shares
        dn_vwap = self.dn_cost / self.dn_shares
        combined = up_vwap + dn_vwap
        self.merge_locked_pnl_usdc += matched * (1.0 - combined)
        self.merged_shares += matched
        self.merge_price_opp = round(opp_eff_px, 6)
        self.merge_combined_cost = round(combined, 6)
        self.merge_t_rel = round(t_rel, 3)

        rem_up = 0.0 if self.up_shares - matched <= _DUST else self.up_shares - matched
        rem_dn = 0.0 if self.dn_shares - matched <= _DUST else self.dn_shares - matched
        self.up_cost = 0.0 if rem_up == 0.0 else max(0.0, self.up_cost - matched * up_vwap)
        self.dn_cost = 0.0 if rem_dn == 0.0 else max(0.0, self.dn_cost - matched * dn_vwap)
        self.up_shares = rem_up
        self.dn_shares = rem_dn

    def _step_active_order(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
        snap: PreOpenTwapSnapshot | None,
    ) -> None:
        order = self._active_order
        if order is None:
            return
        if order.cancel_eff_ns is not None and ts_ns >= order.cancel_eff_ns:
            self._active_order = None
            return
        if ts_ns < order.active_ns:
            return
        sb = book_up if order.outcome == "Up" else book_dn
        if not self._book_fills_limit(sb, order.price):
            return

        was_cancel_inflight = order.cancel_req_ns is not None
        p0_fav = order.p0_fav_at_submit
        delta_bps = order.delta_bps_at_submit
        if snap is not None:
            p0_fav = snap.p0_up if order.outcome == "Up" else (1.0 - snap.p0_up)
            delta_bps = snap.delta_bps
        self._active_order = None
        self._execute_fill(
            ts_ns=ts_ns,
            outcome=order.outcome,
            qty=order.size,
            price=order.price,
            is_taker=False,
            intent=order.intent,
            was_inflight_cancel=was_cancel_inflight,
            p0_fav_at_fill=p0_fav,
            delta_bps_at_fill=delta_bps,
        )

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: BookTop | None = None,
        book_dn: BookTop | None = None,
    ) -> None:
        """Ingest a causal spot tick (and optional L1 book) into analyzer + shadow simulator."""
        if ts_ns < self._now_ns:
            return
        self.analyzer.on_spot_tick(spot_mid, ts_ns)
        if book_up is not None and book_dn is not None:
            self.on_book_update(ts_ns, book_up, book_dn)
        else:
            self._now_ns = max(self._now_ns, ts_ns)

    def on_book_update(self, ts_ns: int, book_up: BookTop, book_dn: BookTop) -> None:
        """Step causal order fills/cancels, pre-open Maker logic, and mid-window Merge hedge."""
        if ts_ns < self._now_ns:
            return
        self._now_ns = ts_ns
        self.analyzer.on_book_update(ts_ns, book_up, book_dn)
        snap = self.analyzer.snapshot(ts_ns)
        self._step_active_order(ts_ns, book_up, book_dn, snap)

        p = self.params
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        tau = (self.window_end_ns - ts_ns) / 1e9
        if tau <= 0.0:
            self._request_cancel(ts_ns, "window_expired")
            return

        # 1. Pre-Open Entry Window: [entry_start_t_rel, entry_end_t_rel]
        if p.entry_start_t_rel - 1e-9 <= t_rel <= p.entry_end_t_rel + 1e-9:
            if not self.entry_filled and self.abs_net < _DUST:
                self._step_preopen_entry(ts_ns, book_up, book_dn, snap)
            return

        # Cancel any resting ENTRY order once we leave the pre-open entry window
        if self._active_order is not None and self._active_order.intent == "ENTRY":
            self._request_cancel(ts_ns, "entry_cutoff")

        # 2. Mid-Window Maker/Taker Opponent Hedge & MERGE (< 0.98 combined cost)
        if (
            p.merge_enabled
            and t_rel >= p.merge_start_t_rel - 1e-9
            and tau >= p.merge_cutoff_tau_sec - 1e-9
            and self.abs_net > _DUST
        ):
            self._step_merge_hedge(ts_ns, book_up, book_dn)
        elif (
            tau < p.merge_cutoff_tau_sec - 1e-9
            and self._active_order is not None
            and self._active_order.intent == "MERGE_HEDGE"
        ):
            self._request_cancel(ts_ns, "merge_cutoff")

    def _step_preopen_entry(
        self,
        ts_ns: int,
        book_up: BookTop,
        book_dn: BookTop,
        snap: PreOpenTwapSnapshot | None,
    ) -> None:
        p = self.params
        order = self._active_order

        # Evaluate active ENTRY order for Cancel-on-Fade or direction flip
        if order is not None and order.intent == "ENTRY":
            if snap is None:
                self._request_cancel(ts_ns, "cancel_on_fade")
                return
            wrong_dir = (snap.delta_bps > 0.0 and order.outcome != "Up") or (
                snap.delta_bps < 0.0 and order.outcome != "Down"
            )
            faded = abs(snap.delta_bps) < p.cancel_delta_bps_thresh - 1e-9
            if wrong_dir or faded:
                self._request_cancel(ts_ns, "cancel_on_fade")
                return

            sb = book_up if order.outcome == "Up" else book_dn
            target_bid = _post_only_bid(sb, p.bid_offset_ticks)
            p0_fav = snap.p0_up if order.outcome == "Up" else (1.0 - snap.p0_up)
            if (
                target_bid is None
                or target_bid < p.min_bid_price - 1e-9
                or target_bid > p.max_bid_price + 1e-9
                or (p0_fav - order.price) * 100.0 < p.min_p0_edge_cents - 1e-9
            ):
                self._request_cancel(ts_ns, "price_or_edge_lost")
                return
            drift_ticks = abs(target_bid - order.price) / _TICK
            if drift_ticks > p.requote_max_ticks + 1e-9:
                self._request_cancel(ts_ns, "requote")
            return

        if order is not None or snap is None:
            return
        if abs(snap.delta_bps) < p.delta_bps_thresh - 1e-9:
            return

        fav_side: Outcome = "Up" if snap.delta_bps > 0.0 else "Down"
        sb = book_up if fav_side == "Up" else book_dn
        if sb.ask <= 0.0 or sb.bid <= 0.0 or (sb.ask - sb.bid) > p.max_book_spread + 1e-9:
            return
        bid_px = _post_only_bid(sb, p.bid_offset_ticks)
        if bid_px is None or bid_px < p.min_bid_price - 1e-9 or bid_px > p.max_bid_price + 1e-9:
            return

        p0_fav = snap.p0_up if fav_side == "Up" else (1.0 - snap.p0_up)
        if (p0_fav - bid_px) * 100.0 < p.min_p0_edge_cents - 1e-9:
            return

        self._submit_maker(
            ts_ns=ts_ns,
            outcome=fav_side,
            price=bid_px,
            size=min(p.order_size, p.max_net_shares),
            intent="ENTRY",
            p0_fav=p0_fav,
            delta_bps=snap.delta_bps,
        )

    def _step_merge_hedge(self, ts_ns: int, book_up: BookTop, book_dn: BookTop) -> None:
        dom = self.dominant_side
        dom_vwap = self.dominant_vwap
        if dom is None or dom_vwap is None:
            return
        opp: Outcome = "Down" if dom == "Up" else "Up"
        ob = book_dn if opp == "Down" else book_up
        qty = self.abs_net
        p = self.params

        # Strict < merge_max_combined_cost (e.g., dom_vwap + opp_px < 0.98)
        raw_cap = p.merge_max_combined_cost - dom_vwap - 1e-6
        if raw_cap < _TICK:
            if self._active_order is not None and self._active_order.intent == "MERGE_HEDGE":
                self._request_cancel(ts_ns, "merge_unprofitable")
            return

        if p.merge_hedge_mode == "taker_merge":
            if ob.ask > 0.0 and ob.ask < 1.0:
                eff_ask = effective_taker_price(ob.ask, p.taker_fee_theta)
                if dom_vwap + eff_ask < p.merge_max_combined_cost - 1e-9:
                    self._execute_fill(
                        ts_ns=ts_ns,
                        outcome=opp,
                        qty=qty,
                        price=ob.ask,
                        is_taker=True,
                        intent="MERGE_HEDGE",
                        was_inflight_cancel=False,
                        p0_fav_at_fill=0.5,
                        delta_bps_at_fill=0.0,
                    )
            return

        max_opp_bid = round_down_tick(raw_cap, _TICK)
        if max_opp_bid < _TICK:
            return
        opp_peg = _post_only_bid(ob, 0)
        if opp_peg is None:
            return

        if p.merge_hedge_mode == "touch_maker" and opp_peg > max_opp_bid + 1e-9:
            if self._active_order is not None and self._active_order.intent == "MERGE_HEDGE":
                self._request_cancel(ts_ns, "merge_out_of_band")
            return

        target_px = min(opp_peg, max_opp_bid)
        order = self._active_order
        if order is not None:
            if order.intent != "MERGE_HEDGE" or order.outcome != opp:
                self._request_cancel(ts_ns, "intent_change")
                return
            if abs(target_px - order.price) > p.requote_max_ticks * _TICK + 1e-9:
                self._request_cancel(ts_ns, "merge_requote")
            return

        self._submit_maker(
            ts_ns=ts_ns,
            outcome=opp,
            price=target_px,
            size=qty,
            intent="MERGE_HEDGE",
            p0_fav=0.5,
            delta_bps=0.0,
        )

    def settle(self, winner: Outcome) -> ShadowSimResult:
        """Compute exact realized PnL & diagnostics upon binary contract resolution."""
        payout_unhedged = self.up_shares if winner == "Up" else self.dn_shares
        cost_unhedged = self.up_cost + self.dn_cost
        unhedged_pnl = payout_unhedged - cost_unhedged
        total_pnl = self.merge_locked_pnl_usdc + unhedged_pnl
        roi_pct = (
            (total_pnl / self.total_gross_cost_usdc) * 100.0
            if self.total_gross_cost_usdc > _DUST
            else 0.0
        )
        return ShadowSimResult(
            condition_id=self.condition_id,
            winner=winner,
            entry_filled=self.entry_filled,
            entry_side=self.entry_side,
            entry_price=self.entry_price,
            entry_t_rel=self.entry_t_rel,
            entry_delta_bps=self.entry_delta_bps,
            entry_p0_fav=self.entry_p0_fav,
            entry_shares=self.entry_shares,
            adverse_inflight_fills=self.adverse_inflight_fills,
            stale_quote_captures=self.stale_quote_captures,
            cancel_on_fade_count=self.cancel_on_fade_count,
            cancels_by_reason=dict(self.cancels_by_reason),
            merged_shares=self.merged_shares,
            merge_price_opp=self.merge_price_opp,
            merge_combined_cost=self.merge_combined_cost,
            merge_t_rel=self.merge_t_rel,
            merge_locked_pnl_usdc=self.merge_locked_pnl_usdc,
            unhedged_pnl_usdc=unhedged_pnl,
            total_cost_usdc=self.total_gross_cost_usdc,
            total_pnl_usdc=total_pnl,
            roi_pct=roi_pct,
        )

    def get_metrics(self) -> dict[str, Any]:
        """Return live telemetry snapshot for monitoring and shadow logging."""
        return {
            "condition_id": self.condition_id,
            "entry_filled": self.entry_filled,
            "entry_side": self.entry_side,
            "entry_price": self.entry_price,
            "entry_t_rel": self.entry_t_rel,
            "entry_delta_bps": self.entry_delta_bps,
            "entry_p0_fav": self.entry_p0_fav,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "merged_shares": self.merged_shares,
            "merge_locked_pnl_usdc": round(self.merge_locked_pnl_usdc, 4),
            "orders_submitted": self.orders_submitted,
            "adverse_inflight_fills": self.adverse_inflight_fills,
            "stale_quote_captures": self.stale_quote_captures,
            "cancel_on_fade_count": self.cancel_on_fade_count,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "opening_twap_k": self.analyzer.opening_twap_k,
            "delta_t0_bps": self.analyzer.delta_t0_bps,
        }
