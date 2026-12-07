"""Strictly causal Pre-Open (-90s..-65s) Mean-Reversion state machine for BTC 5m.

Implements the frozen 4-factor spot-only ``MR_Price4`` pre-TWAP signal validated across
211,071 two-year BTC 5m windows (Strict OOS: 56.45% WR, +4.70c/sh after 1.25c fee,
12/12 positive OOS months) and 409 real Polymarket windows (66.0% WR, +14.25c/sh):

- Evaluates strictly BEFORE ``t_rel = -65s`` (prior to the opening 60s Chainlink TWAP
  forming during ``[-60s, 0s]``) so Polymarket MMs have not yet repriced the book.
- Logs ``-90s`` and ``-65s`` pre-open CLOB probes on every window so 48h shadow runs
  empirically verify ``P(target_ask <= 0.51 | P05/P95) >= 90%``.
- Executes strictly 100% Buy-Only Capped-FAK Taker (``max_ask <= 0.51``), then Pure Hold
  to expiry (``TP_LOCK = OFF``, ``SL = OFF``).
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from poly_mm import state_machine as _sm

_WP, _OI = _sm.WindowPhase, _sm.OrderIntent
_TICK = 0.01
_DESYNC_THR = 0.02
_TAKER_INFLIGHT_NS = 1_500_000_000

# Train-frozen (2024-11-26..2025-11-30, n=106,347) standardization stats for MR_Price4
_MR_PRICE4_STATS: dict[str, tuple[float, float]] = {
    "r_0_5m": (-0.0002, 1.0230),
    "r_5_15m": (0.0015, 0.9907),
    "r_15_60m": (0.0160, 0.9114),
    "r_60_240m": (0.0506, 1.0140),
}
_MR_PRICE4_WEIGHTS: dict[str, float] = {
    "r_0_5m": 0.30,
    "r_5_15m": 0.30,
    "r_15_60m": 0.30,
    "r_60_240m": 0.10,
}


class PreOpenMr5mParams(BaseModel):
    """Frozen parameters for Pre-TWAP (-90s..-65s) BTC 5m Mean-Reversion."""

    model_config = ConfigDict(extra="forbid")

    interval_mins: int = Field(default=5, gt=0)
    probe_early_t_rel: float = Field(default=-90.0, lt=0.0)
    entry_start_t_rel: float = Field(default=-70.0, lt=0.0)
    entry_cutoff_t_rel: float = Field(default=-65.0, lt=0.0)
    hi_cutoff: float = Field(default=0.87, gt=0.0)
    lo_cutoff: float = Field(default=-0.87, lt=0.0)
    max_ask: float = Field(default=0.51, ge=0.01, le=0.99)
    min_ask: float = Field(default=0.45, ge=0.01, le=0.99)
    max_book_spread: float = Field(default=0.03, gt=0.0, le=1.0)
    reject_complement_desync: bool = True
    order_size: float = Field(default=5.0, gt=0.0)
    max_net_shares: float = Field(default=5.0, gt=0.0)
    taker_slip_cap: float = Field(default=0.0, ge=0.0, le=0.10)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    min_bars_required: int = Field(default=245, ge=65)
    twap_semi_lock_probe_enabled: bool = True


def compute_mr_price4_from_closes(closes: list[float]) -> tuple[float, float] | None:
    """Compute strictly causal ``(score_price4, rv60_bps)`` from closed 1m bar closes.

    Returns ``None`` if fewer than 242 closed 1m bars are available.
    Positive score predicts ``Up`` (fading prior selloff); negative predicts ``Down``.
    """
    n = len(closes)
    if n < 242:
        return None
    ref = n - 1
    # 60-minute realized vol (bps/min) from closed 1m log returns
    lr2_sum = 0.0
    for idx in range(ref - 59, ref + 1):
        c0, c1 = closes[idx - 1], closes[idx]
        if c0 <= 0.0 or c1 <= 0.0:
            return None
        lr = math.log(c1 / c0)
        lr2_sum += lr * lr
    rv60 = max(math.sqrt(lr2_sum / 60.0) * 1e4, 0.5)

    c_ref = closes[ref]
    c_5 = closes[ref - 5]
    c_15 = closes[ref - 15]
    c_60 = closes[ref - 60]
    c_240 = closes[ref - 240]
    if min(c_ref, c_5, c_15, c_60, c_240) <= 0.0:
        return None

    raw = {
        "r_0_5m": math.log(c_ref / c_5) * 1e4 / (rv60 * math.sqrt(5.0)),
        "r_5_15m": math.log(c_5 / c_15) * 1e4 / (rv60 * math.sqrt(10.0)),
        "r_15_60m": math.log(c_15 / c_60) * 1e4 / (rv60 * math.sqrt(45.0)),
        "r_60_240m": math.log(c_60 / c_240) * 1e4 / (rv60 * math.sqrt(180.0)),
    }
    weighted_sum = 0.0
    for key, w in _MR_PRICE4_WEIGHTS.items():
        mu, sd = _MR_PRICE4_STATS[key]
        z = max(-5.0, min(5.0, (raw[key] - mu) / sd))
        weighted_sum += w * z
    return (-weighted_sum, rv60)


class PreOpenMr5mStateMachine:
    """Strictly causal Pre-Open (-90s..-65s) BTC 5m Mean-Reversion state machine."""

    def __init__(
        self,
        condition_id: str,
        window_start_ns: int,
        window_end_ns: int,
        params: PreOpenMr5mParams,
        *,
        tracker: Any | None = None,
    ) -> None:
        self.condition_id = condition_id
        self.window_start_ns = window_start_ns
        self.window_end_ns = window_end_ns
        self.params = params
        self._tracker = tracker

        self.effective_order_size = params.order_size
        self.effective_max_net_shares = params.max_net_shares
        self.spot_open: float | None = None
        self.sizing_decision: Any = None
        self.active_order: _sm.ActiveOrder | None = None
        self.last_mid_up: float | None = None
        self.last_best_bid_peg: float | None = None
        self.last_p_twap_bs_up: float | None = None
        self.sizing_frozen: bool = False
        self.phase: _sm.WindowPhase = _WP.IDLE

        self.up_shares: float = 0.0
        self.dn_shares: float = 0.0
        self.up_cost: float = 0.0
        self.dn_cost: float = 0.0
        self.merged_shares: float = 0.0
        self.pending_merge_shares: float = 0.0
        self.total_fees: float = 0.0
        self.flips: int = 0
        self.tp_cycles: int = 0
        self.maker_fills: int = 0
        self.taker_fills: int = 0
        self.merge_requests: int = 0
        self.cancels_by_reason: dict[str, int] = {}
        self.blocked_by_reason: dict[str, int] = {}

        self._now: int = 0
        self._pending_taker_id: str | None = None
        self._pending_taker_ns: int = 0
        self._entry_attempted: bool = False
        self._probe_90_done: bool = False
        self._probe_65_done: bool = False
        self.pending_probes: list[dict[str, Any]] = []
        self.last_score_price4: float | None = None
        self.last_rv60_bps: float | None = None
        self._twap_probe: Any | None = None
        if params.twap_semi_lock_probe_enabled:
            from poly_mm.twap_preopen_probe import PreOpenTwapSemiLockAnalyzer

            self._twap_probe = PreOpenTwapSemiLockAnalyzer(
                condition_id=condition_id,
                window_start_ns=window_start_ns,
                window_end_ns=window_end_ns,
            )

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
        if self.up_shares > self.dn_shares + 1e-6:
            return "Up"
        if self.dn_shares > self.up_shares + 1e-6:
            return "Down"
        return None

    @property
    def dominant_vwap(self) -> float | None:
        side = self.dominant_side
        if side == "Up" and self.up_shares > 1e-9:
            return self.up_cost / self.up_shares
        if side == "Down" and self.dn_shares > 1e-9:
            return self.dn_cost / self.dn_shares
        return None

    def open_inventory_value_usdc(self) -> float:
        matched = self.matched_shares
        net_up = max(0.0, self.up_shares - matched)
        net_dn = max(0.0, self.dn_shares - matched)
        mid_up = self.last_mid_up if self.last_mid_up is not None else 0.5
        mid_up = max(0.01, min(0.99, mid_up))
        return matched + net_up * mid_up + net_dn * (1.0 - mid_up)

    def set_spot_open(self, spot_open: float, *, clean: bool = True) -> None:
        _ = clean
        if spot_open > 0.0:
            self.spot_open = float(spot_open)

    def _record_blocked(self, reason: str) -> None:
        self.blocked_by_reason[reason] = self.blocked_by_reason.get(reason, 0) + 1

    def _compute_score(self, ts_ns: int) -> tuple[float, float] | None:
        if self._tracker is None or not hasattr(self._tracker, "_causal_bars"):
            return None
        bars = self._tracker._causal_bars(ts_ns)
        if len(bars) < self.params.min_bars_required:
            return None
        closes = [float(b.close) for b in bars[-260:]]
        res = compute_mr_price4_from_closes(closes)
        if res is not None:
            self.last_score_price4, self.last_rv60_bps = res
        return res

    def _emit_probe(
        self,
        tag: str,
        t_rel: float,
        book_up: _sm.BookTop,
        book_dn: _sm.BookTop,
        score_pair: tuple[float, float] | None,
    ) -> None:
        p = self.params
        score = score_pair[0] if score_pair is not None else None
        rv60 = score_pair[1] if score_pair is not None else None
        target_side: _sm.Outcome | None = None
        if score is not None:
            if score >= p.hi_cutoff:
                target_side = "Up"
            elif score <= p.lo_cutoff:
                target_side = "Down"
        target_ask = (
            book_up.ask
            if target_side == "Up"
            else (book_dn.ask if target_side == "Down" else None)
        )
        self.pending_probes.append(
            {
                "tag": tag,
                "condition_id": self.condition_id,
                "window_start_sec": self.window_start_ns // 1_000_000_000,
                "t_rel": round(t_rel, 1),
                "score_price4": round(score, 4) if score is not None else None,
                "rv60_bps": round(rv60, 2) if rv60 is not None else None,
                "target_side": target_side,
                "target_ask": round(target_ask, 4) if target_ask is not None else None,
                "ask_le_51": bool(target_ask is not None and target_ask <= p.max_ask + 1e-9),
                "up_bid": round(book_up.bid, 4),
                "up_ask": round(book_up.ask, 4),
                "up_ask_sz": round(book_up.ask_size, 1),
                "dn_bid": round(book_dn.bid, 4),
                "dn_ask": round(book_dn.ask, 4),
                "dn_ask_sz": round(book_dn.ask_size, 1),
            }
        )

    def _absorb_twap_probes(self) -> None:
        if self._twap_probe is None:
            return
        emitted = self._twap_probe.drain_probes()
        if emitted:
            self.pending_probes.extend(emitted)

    def drain_probes(self) -> list[dict[str, Any]]:
        self._absorb_twap_probes()
        out = list(self.pending_probes)
        self.pending_probes.clear()
        return out

    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        _ = ts_ns
        return None

    def on_book_update(
        self, ts_ns: int, book_up: _sm.BookTop, book_dn: _sm.BookTop
    ) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        if self._twap_probe is not None:
            self._twap_probe.on_book_update(ts_ns, book_up, book_dn)
            self._absorb_twap_probes()
        p = self.params
        tau = (self.window_end_ns - ts_ns) / 1e9
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if book_up.bid > 0.0 and book_up.ask > 0.0:
            self.last_mid_up = 0.5 * (book_up.bid + book_up.ask)
        if tau <= 0.0:
            self.phase = _WP.EXPIRED
            return []

        # 1. Record empirical -90s and -65s pre-open CLOB probes on every window
        if not self._probe_90_done and p.probe_early_t_rel <= t_rel < p.entry_cutoff_t_rel + 2.0:
            self._probe_90_done = True
            self._emit_probe("probe_90s", t_rel, book_up, book_dn, self._compute_score(ts_ns))

        if t_rel < p.entry_start_t_rel - 1e-9:
            self._record_blocked("preopen_too_early")
            return []

        if (
            not self._probe_65_done
            and p.entry_start_t_rel - 1e-9 <= t_rel <= p.entry_cutoff_t_rel + 5.0
        ):
            self._probe_65_done = True
            self._emit_probe("probe_65s", t_rel, book_up, book_dn, self._compute_score(ts_ns))

        # 2. Hard cutoff at t_rel > -65s (5s before opening 60s Chainlink TWAP begins)
        if t_rel > p.entry_cutoff_t_rel + 1e-9:
            self._record_blocked("post_preopen_cutoff")
            return []

        if self._entry_attempted or self.abs_net >= 1.0:
            self._record_blocked("max_inventory")
            return []

        if (
            self._pending_taker_id is not None
            and ts_ns - self._pending_taker_ns < _TAKER_INFLIGHT_NS
        ):
            return []

        score_pair = self._compute_score(ts_ns)
        if score_pair is None:
            self._record_blocked("mr_warmup")
            return []
        score, _rv60 = score_pair
        if score >= p.hi_cutoff:
            side: _sm.Outcome = "Up"
        elif score <= p.lo_cutoff:
            side = "Down"
        else:
            self._record_blocked("mr_below_threshold")
            return []

        if (
            p.reject_complement_desync
            and book_up.bid > 0.0
            and book_dn.ask > 0.0
            and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR
        ):
            self._record_blocked("complement_desync")
            return []

        sb = book_up if side == "Up" else book_dn
        if sb.ask <= 0.0 or sb.ask - sb.bid > p.max_book_spread + 1e-9:
            self._record_blocked("preopen_wide_spread")
            return []
        if sb.ask > p.max_ask + 1e-9 or sb.ask < p.min_ask - 1e-9:
            self._record_blocked("preopen_ask_out_of_band")
            return []

        self._entry_attempted = True
        self.phase = _WP.BUILDING
        cap_px = min(
            p.max_ask,
            round(math.ceil((sb.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
        )
        return [_sm.PlaceTakerBuy(side, self.effective_order_size, cap_px, _OI.BUILD)]

    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = max(ts_ns, self._now)
        return []

    def on_spot_tick(
        self,
        spot_mid: float,
        ts_ns: int,
        book_up: _sm.BookTop | None = None,
        book_dn: _sm.BookTop | None = None,
    ) -> list[_sm.Action]:
        if self._twap_probe is not None and spot_mid > 0.0:
            self._twap_probe.observe(ts_ns, spot_mid, book_up, book_dn)
            self._absorb_twap_probes()
        if book_up is not None and book_dn is not None:
            return self.on_book_update(ts_ns, book_up, book_dn)
        self._now = max(ts_ns, self._now)
        return []

    def on_order_acked(
        self,
        client_order_id: str,
        outcome: _sm.Outcome,
        price: float,
        size: float,
        intent: _sm.OrderIntent,
        ts_ns: int,
    ) -> None:
        _ = (client_order_id, outcome, price, size, intent, ts_ns)

    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        _ = (client_order_id, ts_ns)

    def on_taker_submitted(
        self,
        client_order_id: str,
        ts_ns: int,
        shares: float = 0.0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = (shares, intent)
        self._pending_taker_id = client_order_id
        self._pending_taker_ns = max(ts_ns, self._now)

    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None

    def on_order_rejected(
        self,
        client_order_id: str | None = None,
        reason: str = "",
        ts_ns: int = 0,
        intent: _sm.OrderIntent | None = None,
    ) -> None:
        _ = (reason, ts_ns, intent)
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
        _ = intent
        if qty <= 0.0:
            return
        self._now = max(ts_ns, self._now)
        if outcome == "Up":
            self.up_shares += qty
            self.up_cost += qty * price
        else:
            self.dn_shares += qty
            self.dn_cost += qty * price
        self.total_fees += max(0.0, fee)
        self.sizing_frozen = True
        if is_taker:
            self.taker_fills += 1
        else:
            self.maker_fills += 1
        if order_closed and client_order_id in (None, self._pending_taker_id):
            self._pending_taker_id = None

    def on_merge_confirmed(self, merged_shares: float) -> None:
        _ = merged_shares

    def on_merge_complete(self, merged_shares: float) -> None:
        _ = merged_shares

    def set_dynamic_order_size(self, order_size: float, max_net_shares: float) -> None:
        self.effective_order_size = order_size
        self.effective_max_net_shares = max_net_shares

    def set_unfrozen_sizing(self, decision: Any) -> None:
        self.sizing_decision = decision

    def freeze_sizing(self) -> None:
        self.sizing_frozen = True

    def clear_pending_cancel(self, client_order_id: str | None = None) -> None:
        _ = client_order_id

    def pricing_snapshot(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "score_price4": self.last_score_price4,
            "rv60_bps": self.last_rv60_bps,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
        }

    def get_metrics(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "up_shares": self.up_shares,
            "dn_shares": self.dn_shares,
            "merged_shares": self.merged_shares,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "total_fees": self.total_fees,
            "flips": self.flips,
            "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason),
        }
