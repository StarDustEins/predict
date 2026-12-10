"""Ultra-lean, zero-Binance Polymarket-Orderbook-Only Buy-Only MM state machine."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from poly_mm import state_machine as _sm
from poly_mm.intel import (
    MarketIntelSnapshot,
    book_obi_net,
    odds_and_kelly_shares,
    vol_regime_adjustments,
)

_WP, _OI = _sm.WindowPhase, _sm.OrderIntent
_HEDGE, _SL_OI, _SL_WP = (_OI.SOFT_SL, _OI.TP_LOCK), (_OI.SOFT_SL, _OI.HARD_SL), (
    _WP.SOFT_SL, _WP.HARD_SL)
_TICK, _DUST, _STALE_SEC, _WHIP_DB, _LEAD_LOST_BID = 0.01, 1.0, 45.0, 0.005, 0.48
_LEAD_FLIP_DB, _DESYNC_THR = 0.04, 0.015
_MERGE_POLL_NS, _TAKER_INFLIGHT_NS = 15_000_000_000, 1_500_000_000
_HARD_SL_BACKOFF_MS: tuple[int, ...] = (200, 400, 800, 1500)
_BUILD_FAK_BACKOFF_MS: tuple[int, ...] = (2000, 5000, 10000, 20000)
_FAK_KEYS = ("no orders found to match", "fak", "fok", "ioc", "no_match", "no match")
_PKEYS = ("entry_start_sec", "entry_cutoff_sec", "early_ramp_sec", "add_cooldown_sec",
          "tp_min_tau_sec", "book_whipsaw_max_crosses", "book_whipsaw_window_sec",
          "book_shock_window_sec", "book_shock_cooldown_sec", "taker_fee_theta",
          "min_lead_hold_sec")
_PVALS: dict[int, tuple[Any, ...]] = {
    5: (), 15: (360.0, 120.0, 0.0, 12.0, 120.0, 0, 60.0, 5.0, 5.0, 0.05, 15.0),
    60: (1440.0, 300.0, 0.0, 20.0, 300.0, 0, 120.0, 8.0, 6.0, 0.01, 30.0)}


class PurePolyParams(BaseModel):
    """Compact, zero-Binance orderbook-only parameters supporting 5m / 15m / 1h."""
    model_config = ConfigDict(extra="forbid")
    interval_mins: int = Field(default=5, gt=0)
    entry_mode: Literal["maker", "taker_fak"] = "maker"
    sl_enabled: bool = True
    entry_start_sec: float = Field(default=15.0, ge=0.0)
    entry_cutoff_sec: float = Field(default=60.0, ge=0.0)
    early_ramp_sec: float = Field(default=60.0, ge=0.0)
    early_cap_frac: float = Field(default=0.25, gt=0.0, le=1.0)
    entry_min_price: float = Field(default=0.54, ge=0.01, le=0.99)
    entry_max_price: float = Field(default=0.88, ge=0.01, le=0.99)
    order_size: float = Field(default=25.0, gt=0.0)
    max_net_shares: float = Field(default=100.0, gt=0.0)
    add_cooldown_sec: float = Field(default=8.0, ge=0.0)
    no_add_higher: bool = True
    max_flips: int = Field(default=0, ge=0)
    lazy_requote_max_ticks: int = Field(default=2, ge=0)
    min_order_rest_sec: float = Field(default=3.0, ge=0.0)
    keep_cheap_resting_bid: bool = True
    bid_offset_ticks: int = Field(default=0, ge=0, le=10)
    sticky_resting_bid: bool = False
    min_lead_hold_sec: float = Field(default=0.0, ge=0.0)
    post_tp_lockout: bool = False
    max_book_spread: float = Field(default=0.04, gt=0.0, le=1.0)
    max_window_lead_flips: int = Field(default=-1, ge=-1)
    reject_complement_desync: bool = False
    book_whipsaw_max_crosses: int = Field(default=3, ge=0)
    book_whipsaw_window_sec: float = Field(default=30.0, gt=0.0)
    book_shock_cents: float = Field(default=0.06, ge=0.0, le=1.0)
    book_shock_window_sec: float = Field(default=3.0, gt=0.0)
    book_shock_cooldown_sec: float = Field(default=4.0, ge=0.0)
    tp_lock_enabled: bool = True
    tp_max_opp_price: float = Field(default=0.06, ge=0.0, le=0.50)
    tp_min_lock_profit: float = Field(default=0.02, ge=0.0, le=1.0)
    tp_min_tau_sec: float = Field(default=90.0, ge=0.0)
    tp_cancel_hyst_cents: float = Field(default=0.04, ge=0.0, le=0.20)
    soft_sl_loss_cents: float = Field(default=0.22, ge=0.0, le=1.0)
    soft_sl_opp_price: float = Field(default=0.65, ge=0.0, le=1.0)
    hard_sl_loss_cents: float = Field(default=0.34, ge=0.0, le=1.0)
    hard_sl_opp_price: float = Field(default=0.72, ge=0.0, le=1.0)
    hard_sl_max_taker_price: float = Field(default=0.96, ge=0.01, le=0.99)
    taker_slip_cap: float = Field(default=0.04, ge=0.0, le=0.20)
    taker_fee_theta: float = Field(default=0.05, ge=0.0, le=1.0)
    skip_utc_hours: tuple[int, ...] = ()
    entry_band_schedule: tuple[tuple[float, float, float], ...] = ()
    early_tranche_enabled: bool = False
    early_tranche_start_sec: float = Field(default=15.0, ge=0.0)
    early_tranche_end_sec: float = Field(default=120.0, ge=0.0)
    early_tranche_min_price: float = Field(default=0.75, ge=0.01, le=0.99)
    early_tranche_max_price: float = Field(default=0.85, ge=0.01, le=0.99)
    early_tranche_max_spread: float = Field(default=0.02, gt=0.0, le=1.0)
    early_tranche_min_lead_hold_sec: float = Field(default=5.0, ge=0.0)
    early_tranche_max_lead_flips: int = Field(default=0, ge=0)
    early_tranche_shares: float = Field(default=5.0, gt=0.0)
    # Optional L1 OBI, multi-exchange intel vetoes & odds-aware sizing (default off)
    min_book_obi: float = Field(default=-1.0, ge=-1.0, le=1.0)
    max_iv_rv_ratio: float = Field(default=0.0, ge=0.0, le=10.0)
    max_ret_5m_exhaustion_bps: float = Field(default=0.0, ge=0.0, le=500.0)
    max_perp_ofi_15m_chase: float = Field(default=0.0, ge=0.0, le=0.50)
    up_lead_min_cb_prem_z_4h: float | None = Field(default=None, ge=-10.0, le=10.0)
    odds_aware_sizing: bool = False
    ref_entry_price: float = Field(default=0.88, gt=0.01, le=0.99)
    min_order_shares: float = Field(default=5.0, gt=0.0)
    intel_stale_ttl_sec: float = Field(default=300.0, ge=30.0, le=3600.0)
    # Self-healing 3-state volatility regime adaptation (opt-in; fail-open to NORMAL)
    vol_regime_adapt_enabled: bool = False
    vol_elevated_min_price_add: float = Field(default=0.04, ge=0.0, le=0.20)
    vol_elevated_size_mult: float = Field(default=0.65, gt=0.1, le=1.0)
    vol_extreme_min_price_add: float = Field(default=0.07, ge=0.0, le=0.20)
    vol_extreme_size_mult: float = Field(default=0.50, gt=0.1, le=1.0)
    vol_extreme_max_tau_sec: float = Field(default=300.0, ge=0.0)

    @model_validator(mode="after")
    def _validate(self) -> PurePolyParams:
        if (self.entry_min_price > self.entry_max_price or self.order_size > self.max_net_shares
                or self.hard_sl_loss_cents < self.soft_sl_loss_cents
                or self.hard_sl_opp_price < self.soft_sl_opp_price):
            raise ValueError("Invalid price band, sizing, or SL thresholds")
        if self.early_tranche_enabled and (
            self.early_tranche_min_price > self.early_tranche_max_price
            or self.early_tranche_start_sec > self.early_tranche_end_sec
            or self.early_tranche_shares > self.max_net_shares
        ):
            raise ValueError("Invalid early_tranche parameters")
        if any(not (0 <= h <= 23) for h in self.skip_utc_hours):
            raise ValueError("skip_utc_hours entries must be in 0..23")
        for max_t, lo, hi in self.entry_band_schedule:
            if max_t < 0.0 or not (0.01 <= lo <= hi <= 0.99):
                raise ValueError("Invalid entry_band_schedule knot")
        return self
    @classmethod
    def for_interval(cls, interval_mins: int, **overrides: Any) -> PurePolyParams:
        s, vals = max(1.0, interval_mins / 5.0), _PVALS.get(interval_mins)
        base = dict(zip(_PKEYS, vals, strict=False)) if vals is not None else dict(
            entry_start_sec=min(120.0, 15.0 * s**0.5), entry_cutoff_sec=min(600.0, 60.0 * s**0.5),
            early_ramp_sec=min(900.0, 60.0 * s**0.7), tp_min_tau_sec=min(900.0, 90.0 * s**0.6),
            taker_fee_theta=0.01 if interval_mins >= 60 else 0.05)
        return cls(**(base | {"interval_mins": interval_mins} | overrides))


class PurePolyStateMachine:
    """Zero-Binance, Polymarket L1 orderbook-only, 100% Buy-Only state machine."""
    def __init__(
        self, condition_id: str, window_start_ns: int, window_end_ns: int, params: PurePolyParams
    ) -> None:
        self.condition_id, self.params = condition_id, params
        self.window_start_ns, self.window_end_ns = window_start_ns, window_end_ns
        self.effective_order_size, self.effective_max_net_shares = (
            params.order_size, params.max_net_shares)
        self.spot_open = self.sizing_decision = self.active_order = self._pcid = None
        self._intel: MarketIntelSnapshot | None = None
        self._pending_taker_sl_id = self.last_mid_up = self.last_best_bid_peg = None
        self._pending_taker_intent: _sm.OrderIntent | None = None
        self.last_p_twap_bs_up, self.sizing_frozen = None, False
        self.phase, self._in_sl = _WP.IDLE, False
        self.up_shares = self.dn_shares = self.up_cost = self.dn_cost = 0.0
        self.merged_shares = self.pending_merge_shares = self.total_fees = 0.0
        self.flips = self.sl_exits = self.reversals_entered = self.tp_cycles = 0
        self.maker_fills = self.taker_fills = self.merge_requests = self.total_whipsaw_crosses = 0
        self.total_lead_flips = 0
        self._lead_side: _sm.Outcome | None = None
        self._now = self.last_add_ns = self.last_merge_req_ns = self._shock_ns = self._sign = 0
        self.cancel_cooldown_until_ns = self._tsl_ns = self._hsl_rej = self._hsl_until = 0
        self._tbld_rej = self._tbld_until = 0
        self._hold_side: _sm.Outcome | None = None
        self._hold_since_ns: int = 0
        self._early_tranche_filled: bool = False
        self._late_tranche_filled: bool = False
        self._pending_tranche: Literal["early", "late"] | None = None
        self._ring, self._cross = deque[tuple[int, float]](), deque[int]()
        self.cancels_by_reason, self.blocked_by_reason = dict[str, int](), dict[str, int]()

    duration_sec = property(lambda s: max(0.0, (s.window_end_ns - s.window_start_ns) / 1e9))
    effective_clip_shares = property(lambda s: s.effective_order_size)
    net_shares = property(lambda s: s.up_shares - s.dn_shares)
    abs_net = property(lambda s: abs(s.up_shares - s.dn_shares))
    matched_shares = property(lambda s: min(s.up_shares, s.dn_shares))
    dominant_side = property(lambda s: "Up" if s.net_shares > _DUST else (
        "Down" if s.net_shares < -_DUST else None))
    opposite_side = property(lambda s: None if not (d := s.dominant_side) else (
        "Down" if d == "Up" else "Up"))
    dominant_vwap = property(lambda s: s.up_cost / s.up_shares if s.dominant_side == "Up" else (
        s.dn_cost / s.dn_shares if s.dominant_side == "Down" else 0.0))

    def open_inventory_value_usdc(self) -> float:
        m = self.matched_shares
        u = (self.up_shares - m) * self.up_cost / self.up_shares if self.up_shares > 1e-9 else 0.0
        d = (self.dn_shares - m) * self.dn_cost / self.dn_shares if self.dn_shares > 1e-9 else 0.0
        return m + max(0.0, u) + max(0.0, d)
    def set_dynamic_order_size(self, order_size: float, max_net: float | None = None) -> bool:
        busy = self.sizing_frozen or self.active_order or self.maker_fills or self.taker_fills
        if order_size <= 0.0 or busy or max(self.up_shares, self.dn_shares) > 1e-9:
            return False
        self.effective_order_size = order_size
        self.effective_max_net_shares = max(order_size, max_net or self.effective_max_net_shares)
        return True
    def set_unfrozen_sizing(self, decision: Any) -> bool:
        ok = self.set_dynamic_order_size(decision.clip_shares, decision.max_net_shares)
        self.sizing_decision = decision if ok else self.sizing_decision
        return ok
    def freeze_sizing(self) -> None:
        self.sizing_frozen = True
    def _record_blocked(self, r: str) -> None:
        self.blocked_by_reason[r] = self.blocked_by_reason.get(r, 0) + 1
    def _is_taker_sl_inflight(self, ts_ns: int) -> bool:
        return bool(self._pending_taker_sl_id and ts_ns - self._tsl_ns < _TAKER_INFLIGHT_NS)
    def clear_pending_cancel(self, client_order_id: str) -> None:
        self._pcid = None if self._pcid == client_order_id else self._pcid
    def _cancel(self, r: str) -> list[_sm.Action]:
        o = self.active_order
        if o is None or self._pcid == o.client_order_id:
            return []
        self._pcid = o.client_order_id
        self.cancels_by_reason[r] = self.cancels_by_reason.get(r, 0) + 1
        return [_sm.CancelOrder(client_order_id=o.client_order_id, reason=r)]
    def _block(self, r: str, acts: list[_sm.Action], ph: _sm.WindowPhase = _WP.IDLE) -> list[Any]:
        self.phase = ph
        self._record_blocked(r)
        return acts + self._cancel(r)
    def set_spot_open(self, *_: Any, **__: Any) -> None:
        return None
    def on_spot_tick(self, *_: Any, **__: Any) -> list[_sm.Action]:
        return []

    def set_intel_snapshot(self, snap: MarketIntelSnapshot | None) -> None:
        """Attach latest immutable external ``MarketIntelSnapshot`` (fail-open)."""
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
        if (
            side == "Up"
            and p.up_lead_min_cb_prem_z_4h is not None
            and snap.is_coinbase_fresh(ts_ns, ttl)
            and snap.cb_prem_z_4h is not None
            and snap.cb_prem_z_4h < p.up_lead_min_cb_prem_z_4h - 1e-9
        ):
            return "cb_prem_discount"
        return None
    @staticmethod
    def _bid_peg(b: _sm.BookTop, offset_ticks: int = 0) -> float | None:
        tk = min(math.floor(b.bid / _TICK + 1e-9) - offset_ticks,
                 math.floor((b.ask - _TICK) / _TICK + 1e-9))
        return round(tk * _TICK, 4) if (b.bid > 0.0 and b.ask > _TICK and tk >= 1) else None

    def _entry_band(self, t_rel: float) -> tuple[float, float]:
        p = self.params
        for max_t, lo, hi in p.entry_band_schedule:
            if t_rel <= max_t + 1e-9:
                return lo, hi
        return p.entry_min_price, p.entry_max_price

    def _update_mid(self, ts_ns: int, up: _sm.BookTop, dn: _sm.BookTop) -> float | None:
        u, d = 0.0 < up.bid < up.ask < 1.0, 0.0 < dn.bid < dn.ask < 1.0
        if not (u or d):
            return None
        mid = 0.25 * (up.bid + up.ask + 2.0 - dn.bid - dn.ask) if (u and d) else (
            0.5 * (up.bid + up.ask) if u else 1.0 - 0.5 * (dn.bid + dn.ask))
        self.last_mid_up, p = mid, self.params
        if self._ring and self._ring[-1][0] == ts_ns:
            self._ring.pop()
        self._ring.append((ts_ns, mid))
        keep = ts_ns - int(max(30.0, p.book_whipsaw_window_sec, p.book_shock_window_sec) * 1e9)
        while self._ring and self._ring[0][0] < keep:
            self._ring.popleft()
        t_rel = (ts_ns - self.window_start_ns) / 1e9
        if p.early_tranche_enabled and t_rel < p.entry_start_sec - 1e-9:
            band_min = p.early_tranche_min_price
        else:
            band_min, _ = self._entry_band(t_rel)
        fav_now: _sm.Outcome = "Up" if up.bid >= dn.bid else "Down"
        fav_ref = (
            (up.ask if fav_now == "Up" else dn.ask)
            if p.entry_mode == "taker_fak"
            else (up.bid if fav_now == "Up" else dn.bid)
        )
        if fav_ref >= band_min - 1e-9:
            if self._hold_side != fav_now or self._hold_since_ns == 0:
                self._hold_side, self._hold_since_ns = fav_now, ts_ns
        else:
            self._hold_side, self._hold_since_ns = None, 0
        sign = 1 if mid >= 0.50 + _WHIP_DB else (-1 if mid <= 0.50 - _WHIP_DB else 0)
        if sign and self._sign not in (0, sign):
            self._cross.append(ts_ns)
            self.total_whipsaw_crosses += 1
        self._sign = sign or self._sign
        while self._cross and self._cross[0] < ts_ns - int(p.book_whipsaw_window_sec * 1e9):
            self._cross.popleft()
        ls: _sm.Outcome | None = ("Up" if mid >= 0.50 + _LEAD_FLIP_DB else (
            "Down" if mid <= 0.50 - _LEAD_FLIP_DB else None))
        if ls is not None:
            if self._lead_side is not None and ls != self._lead_side:
                self.total_lead_flips += 1
            self._lead_side = ls
        return mid
    def _shock(self, side: _sm.Outcome, ts_ns: int) -> bool:
        p, cur = self.params, self.last_mid_up
        s = max(ts_ns - int(p.book_shock_window_sec * 1e9), self._shock_ns)
        adv = ((m - cur if side == "Up" else cur - m) for t, m in self._ring if t >= s)
        if cur is None or (thr := p.book_shock_cents) <= 0.0 or max(adv, default=0.0) < thr - 1e-9:
            return False
        self._shock_ns = ts_ns
        self.cancel_cooldown_until_ns = ts_ns + int(p.book_shock_cooldown_sec * 1e9)
        return True
    def check_merge(self, ts_ns: int) -> _sm.RequestMerge | None:
        self._now = ts_ns = max(ts_ns, self._now)
        m = self.matched_shares
        poll = self.pending_merge_shares > 0.0 and ts_ns - self.last_merge_req_ns >= _MERGE_POLL_NS
        if m < _DUST or (m - self.pending_merge_shares < _DUST and not poll):
            return None
        self.pending_merge_shares, self.last_merge_req_ns = m, ts_ns
        self.merge_requests += 1
        return _sm.RequestMerge(condition_id=self.condition_id, matched_shares=m)
    def on_timer(self, ts_ns: int) -> list[_sm.Action]:
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau, ao = (self.window_end_ns - ts_ns) / 1e9, self.active_order
        if tau <= 0.0:
            self.phase = _WP.EXPIRED
            return acts + self._cancel("window_expired")
        if tau <= self.params.entry_cutoff_sec and ao and ao.intent == _OI.BUILD:
            return self._block("entry_cutoff", acts)
        if self.phase == _WP.COOLDOWN and ts_ns >= self.cancel_cooldown_until_ns:
            self.phase = _WP.IDLE
        return acts

    def on_book_update(
        self, ts_ns: int, book_up: _sm.BookTop, book_dn: _sm.BookTop
    ) -> list[_sm.Action]:
        """Evaluate Polymarket L1 book and emit deterministic 100% Buy-Only actions."""
        self._now = ts_ns = max(ts_ns, self._now)
        acts: list[_sm.Action] = [m] if (m := self.check_merge(ts_ns)) else []
        tau, t_rel = (self.window_end_ns - ts_ns) / 1e9, (ts_ns - self.window_start_ns) / 1e9
        if tau <= 0.0:
            self.phase = _WP.EXPIRED
            return acts + self._cancel("window_expired")
        mid_up, p = self._update_mid(ts_ns, book_up, book_dn), self.params
        eff_start = (
            min(p.entry_start_sec, p.early_tranche_start_sec)
            if p.early_tranche_enabled
            else p.entry_start_sec
        )
        if t_rel < eff_start - 1e-9:
            return self._block("pre_open", acts)
        dom, opp, qty = self.dominant_side, self.opposite_side, self.abs_net
        vwap, ao = self.dominant_vwap, self.active_order
        if dom and opp:
            ob = book_dn if opp == "Down" else book_up
            peg, ask = self._bid_peg(ob), ob.ask
            ea = 0.0 if ask <= 0.0 else min(0.999, ask + p.taker_fee_theta * ask * (1.0 - ask))
            if (p.sl_enabled and ask >= p.hard_sl_opp_price - 1e-9
                    and ea + vwap >= 1.0 + p.hard_sl_loss_cents - 1e-9):
                if (over := ask > p.hard_sl_max_taker_price + 1e-9) or ts_ns < self._hsl_until:
                    self._record_blocked("hard_sl_max_price" if over else "hard_sl_backoff")
                else:
                    self.phase, self._in_sl = _WP.HARD_SL, True
                    in_o = ao.size if (ao and ao.outcome == opp and ao.intent in _HEDGE) else 0.0
                    acts.extend(self._cancel("hard_sl_override"))
                    if not self._is_taker_sl_inflight(ts_ns) and (safe := qty - in_o) >= _DUST:
                        px = round(math.ceil((ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4)
                        acts.append(_sm.PlaceTakerBuy(
                            opp, safe, min(p.hard_sl_max_taker_price, px), _OI.HARD_SL))
                    return acts
            if self._is_taker_sl_inflight(ts_ns):
                return acts
            tp_cap = min(p.tp_max_opp_price, 1.0 - vwap - p.tp_min_lock_profit)
            if peg is not None and p.tp_lock_enabled and tau >= p.tp_min_tau_sec - 1e-9:
                if peg <= tp_cap + 1e-9:
                    self.phase, self._in_sl = _WP.TP_LOCKING, False
                    return acts + self._reconcile(opp, peg, qty, _OI.TP_LOCK, ts_ns)
            if p.sl_enabled and peg is not None and peg >= max(
                p.soft_sl_opp_price, 1.0 + p.soft_sl_loss_cents - vwap
            ) - 1e-9:
                self.phase, self._in_sl, c = _WP.SOFT_SL, True, self.effective_order_size
                sz = qty if qty - c < _DUST else min(qty, c)
                return acts + self._reconcile(opp, peg, sz, _OI.SOFT_SL, ts_ns)
            if (p.tp_lock_enabled and tau >= p.tp_min_tau_sec - 1e-9
                    and ao and ao.intent == _OI.TP_LOCK and ao.outcome == opp
                    and ao.price <= tp_cap + 1e-9
                    and (peg is None or peg <= p.tp_max_opp_price + p.tp_cancel_hyst_cents + 1e-9)):
                self.phase, self._in_sl = _WP.TP_LOCKING, False
                return acts
        self._in_sl = False
        if ao and ao.intent in _HEDGE:
            return acts + self._cancel("hedge_condition_cleared")
        if ao and ao.intent == _OI.BUILD and self._shock(ao.outcome, ts_ns):
            self.phase = _WP.COOLDOWN
            return acts + self._cancel("book_shock")
        whip = p.book_whipsaw_max_crosses > 0 and len(self._cross) >= p.book_whipsaw_max_crosses
        lead_flp = p.max_window_lead_flips >= 0 and self.total_lead_flips > p.max_window_lead_flips
        flip = self.flips > p.max_flips or (
            dom is None and self.sl_exits > 0 and self.reversals_entered >= p.max_flips)
        tp_lockout = p.post_tp_lockout and dom is None and self.tp_cycles > 0
        skip_hour = bool(
            p.skip_utc_hours and dom is None
            and int((self.window_start_ns // 1_000_000_000) // 3600) % 24 in p.skip_utc_hours
        )
        if (
            p.early_tranche_enabled
            and p.entry_mode == "taker_fak"
            and t_rel < p.entry_start_sec - 1e-9
        ):
            if self._early_tranche_filled or dom is not None:
                return acts
            for bad, why, ph in (
                (ts_ns < self.cancel_cooldown_until_ns, "book_shock_cooldown", _WP.COOLDOWN),
                (t_rel > p.early_tranche_end_sec + 1e-9, "pre_open", _WP.IDLE),
                (tp_lockout, "post_tp_lockout", _WP.IDLE),
                (skip_hour, "skip_utc_hour", _WP.IDLE),
                (flip, "max_flips", _WP.IDLE),
                (self.total_lead_flips > p.early_tranche_max_lead_flips,
                 "early_max_lead_flips", _WP.IDLE),
                (whip, "book_whipsaw", _WP.IDLE),
                (mid_up is None, "invalid_book", _WP.IDLE),
            ):
                if bad:
                    return self._block(why, acts, ph)
            eside: _sm.Outcome = "Up" if mid_up >= 0.50 else "Down"  # type: ignore[operator]
            esb = book_up if eside == "Up" else book_dn
            if (p.reject_complement_desync and book_up.bid > 0.0 and book_dn.ask > 0.0
                    and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR):
                self._record_blocked("complement_desync")
                return acts
            eheld = ((ts_ns - self._hold_since_ns) / 1e9
                     if (self._hold_side == eside and self._hold_since_ns > 0) else 0.0)
            erem = self.effective_max_net_shares - qty
            for bad, why, ph in (
                (self._shock(eside, ts_ns), "book_shock", _WP.COOLDOWN),
                (esb.ask - esb.bid > p.early_tranche_max_spread + 1e-9,
                 "early_wide_spread", _WP.IDLE),
                (erem < _DUST, "max_inventory", _WP.IDLE),
                (p.early_tranche_min_lead_hold_sec > 0.0
                 and eheld < p.early_tranche_min_lead_hold_sec - 1e-9,
                 "early_lead_hold_short", _WP.IDLE),
                (esb.ask < p.early_tranche_min_price - 1e-9
                 or esb.ask > p.early_tranche_max_price + 1e-9 or esb.ask >= 0.99,
                 "early_price_out_of_band", _WP.IDLE),
            ):
                if bad:
                    return self._block(why, acts, ph)
            if ts_ns < self._tbld_until:
                self._record_blocked("taker_build_backoff")
                return acts
            if (
                self._is_taker_sl_inflight(ts_ns)
                or (self._pending_tranche == "early" and ts_ns - self._tsl_ns < 10_000_000_000)
                or (esz := min(p.early_tranche_shares, erem)) < _DUST
            ):
                return acts
            epx = min(
                0.99,
                p.early_tranche_max_price,
                round(math.ceil((esb.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
            )
            self._pending_tranche = "early"
            self.phase = _WP.BUILDING
            return acts + [_sm.PlaceTakerBuy(eside, esz, epx, _OI.BUILD)]
        if p.early_tranche_enabled and p.entry_mode == "taker_fak" and self._late_tranche_filled:
            return self._block("max_inventory", acts)
        for bad, why, ph in (
            (ts_ns < self.cancel_cooldown_until_ns, "book_shock_cooldown", _WP.COOLDOWN),
            (tau <= p.entry_cutoff_sec + 1e-9, "entry_cutoff", _WP.IDLE),
            (tp_lockout, "post_tp_lockout", _WP.IDLE),
            (skip_hour, "skip_utc_hour", _WP.IDLE),
            (flip, "max_flips", _WP.IDLE), (lead_flp, "max_lead_flips", _WP.IDLE),
            (whip, "book_whipsaw", _WP.IDLE), (mid_up is None, "invalid_book", _WP.IDLE),
        ):
            if bad:
                return self._block(why, acts, ph)
        side: _sm.Outcome = dom if dom else ("Up" if mid_up >= 0.50 else "Down")  # type: ignore[operator]
        sb = book_up if side == "Up" else book_dn
        if (p.reject_complement_desync and ao is None and book_up.bid > 0.0 and book_dn.ask > 0.0
                and abs(book_up.bid + book_dn.ask - 1.0) >= _DESYNC_THR):
            self._record_blocked("complement_desync")
            return acts
        peg = self.last_best_bid_peg = self._bid_peg(sb, p.bid_offset_ticks)
        early = p.early_ramp_sec > 0.0 and t_rel < p.early_ramp_sec
        rem = self.effective_max_net_shares * (p.early_cap_frac if early else 1.0) - qty
        add_cd = (
            dom and (ao is None or ao.intent != _OI.BUILD)
            and self.last_add_ns and (ts_ns - self.last_add_ns) / 1e9 < p.add_cooldown_sec
        )
        cap_why = "early_ramp_cap" if early and p.early_cap_frac < 1.0 else "max_inventory"
        held = ((ts_ns - self._hold_since_ns) / 1e9
                if (self._hold_side == side and self._hold_since_ns > 0) else 0.0)
        hold_short = p.min_lead_hold_sec > 0.0 and held < p.min_lead_hold_sec - 1e-9
        ref_px = sb.ask if p.entry_mode == "taker_fak" else sb.bid
        band_min, band_max = self._entry_band(t_rel)
        vol_sz_mult = 1.0
        vol_max_tau: float | None = None
        if dom is None and p.vol_regime_adapt_enabled:
            px_add, vol_sz_mult, vol_max_tau, _ = vol_regime_adjustments(
                self._intel,
                ts_ns,
                ttl_sec=p.intel_stale_ttl_sec,
                elevated_min_price_add=p.vol_elevated_min_price_add,
                elevated_size_mult=p.vol_elevated_size_mult,
                extreme_min_price_add=p.vol_extreme_min_price_add,
                extreme_size_mult=p.vol_extreme_size_mult,
                extreme_max_tau_sec=p.vol_extreme_max_tau_sec or None,
            )
            band_min = min(band_max, round(band_min + px_add, 4))
        for bad, why, ph in (
            (self._shock(side, ts_ns), "book_shock", _WP.COOLDOWN),
            (peg is None and p.entry_mode == "maker", "invalid_book", _WP.IDLE),
            (sb.ask - sb.bid > p.max_book_spread + 1e-9, "wide_spread", _WP.IDLE),
            (rem < _DUST, cap_why, _WP.IDLE), (bool(add_cd), "add_cooldown", _WP.IDLE),
            (hold_short, "lead_hold_short", _WP.IDLE),
            (
                vol_max_tau is not None and tau > vol_max_tau + 1e-9,
                "vol_regime_wait_endgame",
                _WP.IDLE,
            ),
            (ref_px < band_min - 1e-9, "price_out_of_band", _WP.IDLE),
        ):
            if bad:
                if (p.sticky_resting_bid and ao and ao.intent == _OI.BUILD
                        and why in ("wide_spread", "lead_hold_short", "price_out_of_band")):
                    ao_bid = book_up.bid if ao.outcome == "Up" else book_dn.bid
                    if ao_bid < _LEAD_LOST_BID - 1e-9:
                        return self._block("lead_lost", acts, _WP.IDLE)
                    self._record_blocked(why)
                    self.phase = _WP.BUILDING
                    return acts
                return self._block(why, acts, ph)
        allow_late_pyramid = bool(
            p.early_tranche_enabled and p.entry_mode == "taker_fak"
            and self._early_tranche_filled and not self._late_tranche_filled
        )
        upper = (
            min(band_max, vwap)
            if (dom and p.no_add_higher and not allow_late_pyramid)
            else band_max
        )
        if p.entry_mode == "taker_fak":
            if sb.ask > upper + 1e-9 or sb.ask >= 0.99:
                return self._block("price_out_of_band", acts)
            if dom is None:
                veto = self._intel_and_obi_veto(side, ts_ns, book_up, book_dn)
                if veto is not None:
                    return self._block(veto, acts)
            if ts_ns < self._tbld_until:
                self._record_blocked("taker_build_backoff")
                return acts
            if (
                self._is_taker_sl_inflight(ts_ns)
                or (self._pending_tranche == "late" and ts_ns - self._tsl_ns < 10_000_000_000)
                or (sz := min(self.effective_order_size, rem)) < _DUST
            ):
                return acts
            if vol_sz_mult < 0.999:
                sz = max(
                    min(sz, p.min_order_shares),
                    float(math.floor(sz * vol_sz_mult + 1e-9)),
                )
            if p.odds_aware_sizing:
                sz = odds_and_kelly_shares(
                    base_shares=sz,
                    min_shares=p.min_order_shares,
                    actual_ask=sb.ask,
                    ref_entry_price=p.ref_entry_price,
                    odds_aware=True,
                )
            px = min(
                0.99,
                upper,
                round(math.ceil((sb.ask + p.taker_slip_cap) / _TICK - 1e-9) * _TICK, 4),
            )
            if p.early_tranche_enabled:
                self._pending_tranche = "late"
            self.phase = _WP.BUILDING
            return acts + [_sm.PlaceTakerBuy(side, sz, px, _OI.BUILD)]
        if sb.bid > upper + 1e-9 or (peg is not None and peg > upper + 1e-9):
            keep = bool((p.keep_cheap_resting_bid or p.sticky_resting_bid)
                        and ao and ao.intent == _OI.BUILD)
            if keep and ao and ao.outcome == side and (
                p.sticky_resting_bid or band_min - 1e-9 <= ao.price <= upper + 1e-9
            ):
                self.phase = _WP.BUILDING
                return acts
            return self._block(
                "price_out_of_band" if sb.bid > band_max + 1e-9 else "no_add_higher", acts)
        if peg is None or (sz := min(self.effective_order_size, rem)) < _DUST:
            return acts
        self.phase = _WP.BUILDING
        return acts + self._reconcile(side, peg, sz, _OI.BUILD, ts_ns)

    def _reconcile(
        self, outcome: _sm.Outcome, price: float, size: float, intent: _sm.OrderIntent, ts_ns: int
    ) -> list[_sm.Action]:
        ao = self.active_order
        if ao is None:
            return [_sm.PlaceMakerBid(outcome=outcome, price=price, size=size, intent=intent)]
        if self._pcid == ao.client_order_id:
            return []
        if ao.outcome != outcome or ao.intent != intent:
            return self._cancel("intent_change")
        if intent in _HEDGE and abs(size - ao.size) >= _DUST:
            return self._cancel("hedge_resize")
        drift = self.params.lazy_requote_max_ticks * _TICK + 1e-9
        age, is_down = (ts_ns - ao.created_ns) / 1e9, price < ao.price - drift
        if is_down and self.params.sticky_resting_bid and intent == _OI.BUILD:
            return []
        stale = age >= _STALE_SEC and not (self.params.sticky_resting_bid and intent == _OI.BUILD)
        rest = -1.0 if ao.accepted_ns is None else (ts_ns - ao.accepted_ns) / 1e9
        if (abs(price - ao.price) <= drift and not stale) or (
            not is_down and (rest < 0.0 or rest < self.params.min_order_rest_sec - 1e-9)
        ):
            return []
        return self._cancel(
            "requote_down" if is_down else ("stale_order" if stale else "requote"))

    def on_order_acked(self, client_order_id: str, outcome: _sm.Outcome, price: float, size: float,
                       intent: _sm.OrderIntent, ts_ns: int) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        self.active_order = _sm.ActiveOrder(client_order_id, outcome, price, size, intent, ts_ns)
        self._pcid = None if self._pcid == client_order_id else self._pcid
    def on_order_venue_accepted(self, client_order_id: str, ts_ns: int) -> None:
        self._now = ts_ns = max(ts_ns, self._now)
        if self.active_order and self.active_order.client_order_id == client_order_id:
            self.active_order.accepted_ns = self.active_order.accepted_ns or ts_ns
    def on_taker_submitted(self, client_order_id: str, ts_ns: int, shares: float = 0.0,
                           intent: _sm.OrderIntent | None = None) -> None:
        _ = shares
        self._pending_taker_sl_id, self._now = client_order_id, max(ts_ns, self._now)
        self._pending_taker_intent, self._tsl_ns = intent, self._now
    def on_order_canceled(self, client_order_id: str | None = None) -> None:
        if self.active_order and client_order_id in (None, self.active_order.client_order_id):
            self.active_order = None
        self._pcid = None if client_order_id in (None, self._pcid) else self._pcid
        if client_order_id in (None, self._pending_taker_sl_id):
            self._pending_taker_sl_id = None
            self._pending_tranche = None
    def on_order_rejected(self, client_order_id: str | None = None, reason: str = "",
                          ts_ns: int = 0, intent: _sm.OrderIntent | None = None) -> None:
        cid = client_order_id
        was_sl = (
            intent == _OI.HARD_SL
            or (cid is not None and cid == self._pending_taker_sl_id
                and self._pending_taker_intent != _OI.BUILD)
            or (intent is None and self.phase == _WP.HARD_SL and self.active_order is None)
        )
        was_build = (
            not was_sl
            and (
                intent == _OI.BUILD
                or (
                    cid is not None
                    and cid == self._pending_taker_sl_id
                    and self._pending_taker_intent == _OI.BUILD
                )
            )
        )
        self.on_order_canceled(cid)
        if was_sl and (not reason or any(k in reason.lower() for k in _FAK_KEYS)):
            now = self._now = max(ts_ns, self._now) if ts_ns > 0 else self._now
            ms = _HARD_SL_BACKOFF_MS[min(self._hsl_rej, len(_HARD_SL_BACKOFF_MS) - 1)]
            self._hsl_rej += 1
            self._hsl_until = max(self._hsl_until, now + ms * 1_000_000)
        elif was_build and (not reason or any(k in reason.lower() for k in _FAK_KEYS)):
            now = self._now = max(ts_ns, self._now) if ts_ns > 0 else self._now
            ms = _BUILD_FAK_BACKOFF_MS[min(self._tbld_rej, len(_BUILD_FAK_BACKOFF_MS) - 1)]
            self._tbld_rej += 1
            self._tbld_until = max(self._tbld_until, now + ms * 1_000_000)

    def on_fill(self, outcome: _sm.Outcome, qty: float, price: float, is_taker: bool, ts_ns: int,
                fee: float = 0.0, client_order_id: str | None = None,
                intent: _sm.OrderIntent | None = None, order_closed: bool = True) -> None:
        if qty <= 0.0:
            return
        self._now, prev = (ts_ns := max(ts_ns, self._now)), self.dominant_side
        if outcome == "Up":
            self.up_shares, self.up_cost = self.up_shares + qty, self.up_cost + qty * price
        else:
            self.dn_shares, self.dn_cost = self.dn_shares + qty, self.dn_cost + qty * price
        self.sizing_frozen, self.total_fees = True, self.total_fees + max(0.0, fee)
        self.taker_fills += is_taker
        self.maker_fills += not is_taker
        if self.active_order and client_order_id in (None, self.active_order.client_order_id):
            if (rem := self.active_order.size - qty) <= max(1e-6, _DUST * 0.1):
                self.active_order = self._pcid = None
            else:
                self.active_order.size = rem
        if (prev is None or outcome == prev) and (order_closed or self.active_order is None):
            self.last_add_ns = ts_ns
        if (client_order_id == self._pending_taker_sl_id) if client_order_id else is_taker:
            self._hsl_rej = self._hsl_until = 0
            self._tbld_rej = self._tbld_until = 0
            self._pending_taker_sl_id = None if order_closed else self._pending_taker_sl_id
            if intent == _OI.BUILD or (intent is None and not self._in_sl):
                if self._pending_tranche == "early":
                    self._early_tranche_filled = True
                elif self._pending_tranche == "late":
                    self._late_tranche_filled = True
                self._pending_tranche = None
        self.reversals_entered += prev is None and self.sl_exits > 0 and bool(self.dominant_side)
        if prev and outcome != prev and (self.abs_net <= _DUST or self.dominant_side != prev):
            if self._in_sl or intent in _SL_OI or self.phase in _SL_WP:
                self.sl_exits, self.flips, self._in_sl = self.sl_exits + 1, self.flips + 1, False
                self._hsl_rej = self._hsl_until = 0
            elif intent == _OI.TP_LOCK or self.phase == _WP.TP_LOCKING:
                self.tp_cycles += 1
            self.phase = _WP.IDLE
    def on_merge_complete(self, merged_shares: float) -> None:
        if (m := min(max(0.0, merged_shares), self.up_shares, self.dn_shares)) <= 0.0:
            return
        for leg in ("up", "dn"):
            sh, cost = getattr(self, f"{leg}_shares"), getattr(self, f"{leg}_cost")
            rem = 0.0 if sh - m <= 1e-9 else sh - m
            setattr(self, f"{leg}_shares", rem)
            setattr(self, f"{leg}_cost", 0.0 if rem == 0.0 else max(0.0, cost - m * cost / sh))
        self.merged_shares += m
        self.pending_merge_shares = max(0.0, self.pending_merge_shares - m)
    on_merge_confirmed = on_merge_complete

    def pricing_snapshot(self) -> dict[str, Any]:
        p, m = self.last_best_bid_peg, self.last_mid_up
        return dict.fromkeys(("spot_twap_open", "sigma_1m_bps", "p_twap_bs_up",
                              "delta_cents_per_bp")) | {
            "best_bid_peg": None if p is None else round(p, 4), "flips": self.flips,
            "mid_up": None if m is None else round(m, 4), "whipsaw_crosses": len(self._cross),
            "tp_cycles": self.tp_cycles, "sizing_frozen": self.sizing_frozen,
            "effective_clip_shares": self.effective_order_size,
            "effective_max_net_shares": self.effective_max_net_shares,
            "sizing_reason": getattr(self.sizing_decision, "reason", None)}
    def get_metrics(self) -> dict[str, Any]:
        keys = ("condition_id", "up_shares", "dn_shares", "up_cost", "dn_cost", "net_shares",
                "matched_shares", "merged_shares", "dominant_side", "dominant_vwap", "flips",
                "sl_exits", "tp_cycles", "maker_fills", "taker_fills", "merge_requests",
                "total_fees", "total_whipsaw_crosses", "last_mid_up", "last_best_bid_peg")
        return {k: getattr(self, k) for k in keys} | {
            "phase": self.phase.value, "whipsaw_crosses": len(self._cross),
            "hard_sl_rejects": self._hsl_rej, "cancels_by_reason": dict(self.cancels_by_reason),
            "blocked_by_reason": dict(self.blocked_by_reason)}
