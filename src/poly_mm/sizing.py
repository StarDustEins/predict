"""Pure-Python Dynamic Fractional-Kelly & Buffett CPPI Bankroll Compounding Sizer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from poly_mm.config import StrategyParams


@dataclass(frozen=True, slots=True)
class SizingDecision:
    """Immutable per-window sizing & risk-guard decision produced by compute_dynamic_sizing."""

    clip_shares: float
    max_net_shares: float
    equity_usdc: float
    free_usdc: float
    peak_equity_usdc: float
    drawdown_pct: float
    dd_mult: float
    eff_min_free_usdc: float
    capped_by_liquidity: bool
    brake_active: bool
    pause_build: bool
    reason: str
    vol_mult: float = 1.0

    def format_heartbeat(self) -> str:
        """Compact telemetry tag appended to [LIVE]/[PAPER] heartbeats when enabled."""
        base = (
            f"sz={self.clip_shares:.0f}/{self.max_net_shares:.0f} "
            f"hwm={self.peak_equity_usdc:.1f} dd={self.drawdown_pct * 100.0:.1f}%"
        )
        if self.pause_build:
            return f"{base} PAUSE={self.reason}"
        tags: list[str] = []
        if self.brake_active:
            tags.append(f"brk={self.dd_mult:.2f}x")
        if self.vol_mult < 1.0 - 1e-9:
            tags.append(f"vol={self.vol_mult:.2f}x")
        if tags:
            return f"{base} {' '.join(tags)}"
        return base

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_shares": round(self.clip_shares, 4),
            "max_net_shares": round(self.max_net_shares, 4),
            "equity_usdc": round(self.equity_usdc, 4),
            "free_usdc": round(self.free_usdc, 4),
            "peak_equity_usdc": round(self.peak_equity_usdc, 4),
            "drawdown_pct": round(self.drawdown_pct, 6),
            "dd_mult": round(self.dd_mult, 4),
            "vol_mult": round(self.vol_mult, 4),
            "eff_min_free_usdc": round(self.eff_min_free_usdc, 4),
            "capped_by_liquidity": self.capped_by_liquidity,
            "brake_active": self.brake_active,
            "pause_build": self.pause_build,
            "reason": self.reason,
        }


def _floor_step(value: float, step: float) -> float:
    """Floor ``value`` to an exact multiple of ``step``, immune to IEEE-754 boundary drift."""
    if value <= 0.0:
        return 0.0
    return round(math.floor((value + 1e-9) / step) * step, 6)


def compute_dynamic_sizing(
    *,
    equity_usdc: float,
    free_usdc: float,
    peak_equity_usdc: float,
    params: StrategyParams,
    sigma_1m_bps: float | None = None,
    session_risk_mult: float = 1.0,
    portfolio_risk_scale: float = 1.0,
    force_min_bet: bool = False,
) -> SizingDecision:
    """Deterministically compute per-window (clip_shares, max_net_shares) and BUILD guards.

    Enforces:
    - 100% static passthrough when ``params.dynamic_sizing_enabled`` is False
    - 3-tier Buffett/CPPI asymmetric drawdown brake from HWM
    - 2-tier causal ``sigma_1m_bps`` volatility regime throttle
    - Profit-ratchet dynamic free-cash reserve floor
    - Catastrophe-only HWM drawdown stop (pauses BUILD only; never blocks exits/merges)
    - Dual entry + full SL-hedge free-cash affordability clamp
    - Asset-specific CLOB liquidity caps (BTC vs ETH)
    - Graceful single-clip survival floor and No-Orphan-Stub quantization
    """
    eq = max(0.0, float(equity_usdc))
    free = max(0.0, float(free_usdc))
    peak = max(eq, max(0.0, float(peak_equity_usdc)))

    # 1. Static passthrough when dynamic sizing is disabled
    if not params.dynamic_sizing_enabled:
        return SizingDecision(
            clip_shares=params.clip_shares,
            max_net_shares=params.max_net_shares,
            equity_usdc=eq,
            free_usdc=free,
            peak_equity_usdc=peak,
            drawdown_pct=0.0,
            dd_mult=1.0,
            vol_mult=1.0,
            eff_min_free_usdc=params.min_free_balance_usdc,
            capped_by_liquidity=False,
            brake_active=False,
            pause_build=False,
            reason="static_disabled",
        )

    # 2. HWM drawdown calculation
    drawdown_pct = max(0.0, (peak - eq) / peak) if peak > 1e-9 else 0.0

    # 3. Profit-Ratchet Reserve Floor
    eff_min_free = max(params.min_free_balance_usdc, eq * params.dynamic_min_free_reserve_pct)

    # 4. Catastrophe-only Hard Drawdown Stop (BUILD only)
    dd_stop = (
        params.dynamic_max_drawdown_stop_pct > 0.0
        and drawdown_pct >= params.dynamic_max_drawdown_stop_pct - 1e-9
    )

    # 5. 3-Tier CPPI Asymmetric Drawdown Brake (Buffett Rule #1)
    if (
        params.dynamic_dd_brake_3_pct > 0.0
        and drawdown_pct >= params.dynamic_dd_brake_3_pct - 1e-9
    ):
        dd_mult = params.dynamic_dd_brake_3_mult
        brake_active = True
        brake_tag = "dd_brake_3"
    elif (
        params.dynamic_dd_brake_2_pct > 0.0
        and drawdown_pct >= params.dynamic_dd_brake_2_pct - 1e-9
    ):
        dd_mult = params.dynamic_dd_brake_2_mult
        brake_active = True
        brake_tag = "dd_brake_2"
    elif (
        params.dynamic_dd_brake_1_pct > 0.0
        and drawdown_pct >= params.dynamic_dd_brake_1_pct - 1e-9
    ):
        dd_mult = params.dynamic_dd_brake_1_mult
        brake_active = True
        brake_tag = "dd_brake_1"
    else:
        dd_mult = 1.0
        brake_active = False
        brake_tag = ""

    # 6. 2-Tier Causal Volatility Regime Throttle
    vol_mult = 1.0
    vol_tag = ""
    if sigma_1m_bps is not None:
        sig = max(0.0, float(sigma_1m_bps))
        if (
            params.dynamic_vol_throttle_2_bps > 0.0
            and sig >= params.dynamic_vol_throttle_2_bps - 1e-9
        ):
            vol_mult = params.dynamic_vol_throttle_2_mult
            vol_tag = "vol_thr_2"
        elif (
            params.dynamic_vol_throttle_1_bps > 0.0
            and sig >= params.dynamic_vol_throttle_1_bps - 1e-9
        ):
            vol_mult = params.dynamic_vol_throttle_1_mult
            vol_tag = "vol_thr_1"

    # 7. Minimum floors & Fractional-Kelly Risk Target
    step = params.dynamic_share_step
    min_order = max(params.min_order_shares, params.dust_shares)
    min_clip = max(params.dynamic_min_clip_shares, min_order)
    eff_alpha = params.dynamic_max_risk_pct
    if (
        params.dynamic_alpha_high_eq_pct > 0.0
        and params.dynamic_alpha_taper_end_usdc > params.dynamic_alpha_taper_start_usdc
    ):
        if eq >= params.dynamic_alpha_taper_end_usdc:
            eff_alpha = params.dynamic_alpha_high_eq_pct
        elif eq > params.dynamic_alpha_taper_start_usdc:
            frac = (eq - params.dynamic_alpha_taper_start_usdc) / (
                params.dynamic_alpha_taper_end_usdc - params.dynamic_alpha_taper_start_usdc
            )
            eff_alpha = params.dynamic_max_risk_pct + frac * (
                params.dynamic_alpha_high_eq_pct - params.dynamic_max_risk_pct
            )
    eff_session_mult = min(1.0, max(0.0, float(session_risk_mult)))
    eff_portfolio_mult = min(1.5, max(0.0, float(portfolio_risk_scale)))
    eff_risk_pct = min(
        0.50,
        eff_alpha * dd_mult * vol_mult * eff_session_mult * eff_portfolio_mult,
    )
    raw_max_shares = (eq * eff_risk_pct) / params.dynamic_ref_entry_price
    risk_max_shares = max(min_clip, _floor_step(raw_max_shares, step))

    # 8. Hard Liquidity Cap (BTC vs ETH CLOB depth protection)
    liq_net_cap = max(min_clip, _floor_step(params.dynamic_max_net_shares_cap, step))
    liq_clip_cap = max(min_clip, _floor_step(params.dynamic_max_clip_shares, step))
    capped_by_liquidity = risk_max_shares > liq_net_cap + 1e-9
    net_after_liq = min(risk_max_shares, liq_net_cap)

    # 9. Dual Free-Cash Affordability Clamp (Entry Reserve + Full SL Hedge Headroom)
    if params.execution_family in (
        "pure_poly",
        "btc_1h_har_mr",
        "twap_endgame",
        "btc_5m_preopen_mr",
        "almach_btc5m",
        "convex_reversal",
        "regime_mm",
        "apex_alpha",
        "multi_horizon_15m",
    ):
        if params.execution_family in (
            "twap_endgame",
            "btc_5m_preopen_mr",
            "convex_reversal",
            "regime_mm",
            "apex_alpha",
            "multi_horizon_15m",
        ):
            sl_on = False
            sub_cfg: dict[str, object] = {}
        else:
            sub_cfg = (
                (params.pure_poly or {})
                if params.strategy_type == "pure_poly"
                else (
                    (params.almach_btc5m or {})
                    if params.strategy_type == "almach_btc5m"
                    else (params.har_mr_1h or {})
                )
            )
            default_sl = params.strategy_type in ("pure_poly", "almach_btc5m")
            sl_on = bool(sub_cfg.get("sl_enabled", default_sl))
        if sl_on:
            soft_opp = float(sub_cfg.get("soft_sl_opp_price", params.soft_sl_opp_price))
            hard_opp = float(sub_cfg.get("hard_sl_opp_price", params.hard_sl_opp_price))
            slip_cap = float(sub_cfg.get("taker_slip_cap", params.taker_slip_cap))
            worst_hedge_px = min(0.99, max(soft_opp, hard_opp) + slip_cap)
        else:
            worst_hedge_px = 0.0
    else:
        sl_opp_px = max(params.soft_sl_opp_price, params.hard_sl_opp_price)
        worst_hedge_px = min(0.99, sl_opp_px + params.taker_slip_cap)
    sl_hedge_unit_cost = params.dynamic_ref_entry_price + worst_hedge_px
    max_shares_entry = max(0.0, free - eff_min_free) / params.dynamic_ref_entry_price
    max_shares_with_hedge = max(0.0, free - 0.10) / sl_hedge_unit_cost
    affordable_max_shares = _floor_step(min(max_shares_entry, max_shares_with_hedge), step)

    # Priority-ordered BUILD pause checks (never block exits/merges)
    if dd_stop:
        return SizingDecision(
            clip_shares=min_clip,
            max_net_shares=min_clip,
            equity_usdc=eq,
            free_usdc=free,
            peak_equity_usdc=peak,
            drawdown_pct=drawdown_pct,
            dd_mult=dd_mult,
            vol_mult=vol_mult,
            eff_min_free_usdc=eff_min_free,
            capped_by_liquidity=False,
            brake_active=brake_active,
            pause_build=True,
            reason="dd_stop",
        )
    if free < eff_min_free - 1e-9:
        return SizingDecision(
            clip_shares=min_clip,
            max_net_shares=min_clip,
            equity_usdc=eq,
            free_usdc=free,
            peak_equity_usdc=peak,
            drawdown_pct=drawdown_pct,
            dd_mult=dd_mult,
            vol_mult=vol_mult,
            eff_min_free_usdc=eff_min_free,
            capped_by_liquidity=False,
            brake_active=brake_active,
            pause_build=True,
            reason="below_free_reserve",
        )
    if affordable_max_shares < min_clip - 1e-9:
        return SizingDecision(
            clip_shares=min_clip,
            max_net_shares=min_clip,
            equity_usdc=eq,
            free_usdc=free,
            peak_equity_usdc=peak,
            drawdown_pct=drawdown_pct,
            dd_mult=dd_mult,
            vol_mult=vol_mult,
            eff_min_free_usdc=eff_min_free,
            capped_by_liquidity=False,
            brake_active=brake_active,
            pause_build=True,
            reason="insufficient_affordable_cash",
        )

    capped_by_cash = affordable_max_shares < net_after_liq - 1e-9
    eff_max_net = max(min_clip, min(net_after_liq, affordable_max_shares))

    if force_min_bet:
        eff_clip = min_clip
        eff_max_net = min_clip
        capped_by_liquidity = False
        capped_by_cash = False
    # 10. Clip Derivation & No-Orphan-Stub Quantization
    elif eff_max_net < min_clip + min_order - 1e-9:
        # Clean defensive single-clip window (graceful 5/5 floor at small equity / deep brake)
        eff_clip = min(eff_max_net, liq_clip_cap)
        if eff_clip < eff_max_net - 1e-9:
            capped_by_liquidity = True
        eff_max_net = eff_clip
    else:
        raw_clip = _floor_step(eff_max_net * params.dynamic_clip_ratio, step)
        eff_clip = max(min_clip, min(raw_clip, eff_max_net))
        if eff_clip > liq_clip_cap + 1e-9:
            eff_clip = liq_clip_cap
            capped_by_liquidity = True
            if params.dynamic_clip_ratio >= 1.0 - 1e-9:
                eff_max_net = eff_clip
        rem = round(
            eff_max_net - math.floor((eff_max_net + 1e-9) / eff_clip) * eff_clip,
            6,
        )
        if 1e-9 < rem < min_order - 1e-9:
            candidate_clip = round(eff_clip - step, 6)
            if (
                candidate_clip >= min_clip - 1e-9
                and abs(eff_max_net - (candidate_clip + min_order)) <= 1e-9
            ):
                eff_clip = candidate_clip
            else:
                eff_max_net = round(eff_max_net - rem, 6)

    parts: list[str] = []
    if force_min_bet:
        parts.append("risk_min_floor")
    if brake_tag:
        parts.append(brake_tag)
    if vol_tag:
        parts.append(vol_tag)
    if eff_session_mult < 1.0 - 1e-9:
        parts.append("session_scale")
    if abs(eff_portfolio_mult - 1.0) > 1e-6 and not force_min_bet:
        parts.append(f"risk_{eff_portfolio_mult:.2f}x")
    if capped_by_liquidity:
        parts.append("liquidity_cap")
    if capped_by_cash:
        parts.append("cash_cap")
    reason = "+".join(parts) if parts else "kelly_ok"

    return SizingDecision(
        clip_shares=eff_clip,
        max_net_shares=eff_max_net,
        equity_usdc=eq,
        free_usdc=free,
        peak_equity_usdc=peak,
        drawdown_pct=drawdown_pct,
        dd_mult=dd_mult,
        vol_mult=vol_mult,
        eff_min_free_usdc=eff_min_free,
        capped_by_liquidity=capped_by_liquidity,
        brake_active=brake_active,
        pause_build=False,
        reason=reason,
    )


class BankrollTracker:
    """Stateful HWM tracker with startup safety and external withdrawal detection."""

    def __init__(
        self,
        *,
        initial_equity_usdc: float | None = None,
        initial_peak_equity_usdc: float | None = None,
    ) -> None:
        self.peak_equity_usdc: float | None = (
            max(0.0, float(initial_peak_equity_usdc))
            if initial_peak_equity_usdc is not None
            else (
                max(0.0, float(initial_equity_usdc))
                if initial_equity_usdc is not None
                else None
            )
        )
        self.last_equity_usdc: float | None = (
            max(0.0, float(initial_equity_usdc)) if initial_equity_usdc is not None else None
        )
        self.last_free_usdc: float | None = self.last_equity_usdc
        self.last_decision: SizingDecision | None = None
        self._last_flat_equity: float | None = self.last_equity_usdc
        self._last_flat_cum_pnl: float | None = None
        self.external_withdrawal_rebases: int = 0

    def observe_flat(
        self,
        equity_usdc: float,
        cumulative_pnl: float,
        *,
        allow_withdrawal_rebase: bool = True,
        allow_hwm_update: bool = True,
    ) -> bool:
        """Update HWM on a flat (zero open inventory) observation. Returns True if rebased."""
        eq = max(0.0, float(equity_usdc))
        rebased = False
        if self.peak_equity_usdc is None:
            self.peak_equity_usdc = eq
        else:
            if (
                allow_withdrawal_rebase
                and self._last_flat_equity is not None
                and self._last_flat_cum_pnl is not None
                and self.peak_equity_usdc > 0.0
            ):
                actual_delta = eq - self._last_flat_equity
                expected_pnl_delta = cumulative_pnl - self._last_flat_cum_pnl
                external_flow = actual_delta - expected_pnl_delta
                rebase_threshold = max(5.0, 0.10 * self.peak_equity_usdc)
                if external_flow < -rebase_threshold:
                    self.peak_equity_usdc = max(eq, self.peak_equity_usdc + external_flow)
                    self.external_withdrawal_rebases += 1
                    rebased = True
            if allow_hwm_update and eq > self.peak_equity_usdc:
                self.peak_equity_usdc = eq
        if allow_hwm_update:
            self._last_flat_equity = eq
            self._last_flat_cum_pnl = cumulative_pnl
        return rebased

    def evaluate(
        self,
        *,
        equity_usdc: float,
        free_usdc: float,
        params: StrategyParams,
        sigma_1m_bps: float | None = None,
        is_flat: bool = False,
        cumulative_pnl: float = 0.0,
        allow_withdrawal_rebase: bool = True,
        allow_hwm_update: bool = True,
        session_risk_mult: float = 1.0,
        portfolio_risk_scale: float = 1.0,
        force_min_bet: bool = False,
    ) -> tuple[SizingDecision, bool]:
        """Observe balances, update HWM when flat, and compute SizingDecision."""
        eq = max(0.0, float(equity_usdc))
        free = max(0.0, float(free_usdc))
        rebased = False
        if self.peak_equity_usdc is None and eq > 0.0:
            self.peak_equity_usdc = eq
        if is_flat and eq > 0.0:
            rebased = self.observe_flat(
                eq,
                cumulative_pnl,
                allow_withdrawal_rebase=allow_withdrawal_rebase,
                allow_hwm_update=allow_hwm_update,
            )
        peak = self.peak_equity_usdc if self.peak_equity_usdc is not None else eq
        decision = compute_dynamic_sizing(
            equity_usdc=eq,
            free_usdc=free,
            peak_equity_usdc=peak,
            params=params,
            sigma_1m_bps=sigma_1m_bps,
            session_risk_mult=session_risk_mult,
            portfolio_risk_scale=portfolio_risk_scale,
            force_min_bet=force_min_bet,
        )
        self.last_equity_usdc = eq
        self.last_free_usdc = free
        self.last_decision = decision
        return decision, rebased
