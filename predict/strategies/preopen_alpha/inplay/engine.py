"""In-play tail-snipe / reversal-salvage decision engine (pure math, no I/O)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ..execution import DepthLevel, OrderFill, all_in_unit_cost, polymarket_fee, walk_ask_depth
from .constants import INPLAY_CORE_FEATURES
from .features import BarWindowArrays, PerpWindowArrays, extract_inplay_features_fast
from .mathops import brownian_twap_variance_factor, logit, norm_cdf, sigmoid
from .model import (
    _get_inplay_boosters,
    load_inplay_model,
    predict_inplay_prob,
)


@dataclass(slots=True)
class InPlayTailConfig:
    """Risk and signal parameters for real-time last-60s In-Play decisions."""

    enable_module_a: bool = True  # Losing PreOpen: Salvage + Reverse Flip
    enable_module_b: bool = True  # Empty window: Standalone last-60s tail-snipe
    min_secs_left: float = 5.0
    max_secs_left: float = 60.0
    z_v3_60_30_min: float = 1.00  # Hard Chainlink TWAP z floor in [30s, 60s]
    z_v3_30_5_min: float = 0.70  # Hard Chainlink TWAP z floor in [5s, 30s]
    max_lgbm_upgrade: float = 0.035  # LGBM may freely downgrade, but upgrade <= +3.5% vs Gaussian
    max_divergence: float = 0.15  # Anti-adverse-selection guard: p_final - ask <= 0.15
    min_ask: float = 0.70
    max_ask: float = 0.96
    min_ev: float = 0.015
    min_net: float = 0.015
    execution_buffer: float = 0.005
    snipe_stake_usdc: float = 10.0
    max_snipe_usdc: float = 15.0
    salvage_min_bid: float = 0.04
    salvage_min_edge: float = 0.015


@dataclass(slots=True)
class InPlayPreOpenPosition:
    """Open PreOpen position held in the current 5m window (for Module A)."""

    side: Literal["YES", "NO"]
    shares: float
    stake_usdc: float
    avg_price: float


@dataclass(slots=True)
class SalvageSellPlan:
    side: Literal["YES", "NO"]
    shares: float
    avg_bid: float
    min_limit_price: float
    net_proceeds_usdc: float
    net_unit_price: float
    expected_gain_vs_hold: float


@dataclass(slots=True)
class InPlayDecision:
    action: Literal["SKIP", "MODULE_A", "MODULE_B"]
    slug: str
    symbol: str
    secs_left: float
    lead_side: Literal["YES", "NO"]
    z_v3: float
    z_30m: float
    p_cl_gauss: float
    p_lgbm: float
    p_final: float
    rev_ask: float | None
    hold_bid: float | None
    expected_ev: float | None
    salvage: SalvageSellPlan | None
    snipe_fill: OrderFill | None
    skip_reason: str | None
    feature_us: float
    lgbm_us: float
    total_compute_us: float
    known_twap_secs: int
    reference_px: float
    open_ref: float
    live_eff_px: float


def walk_orderbook_sell(
    bid_levels: list[tuple[float, float]],
    *,
    shares_to_sell: float,
    min_acceptable_net_px: float,
    fee_rate: float,
    execution_buffer: float = 0.005,
    tick_size: float = 0.01,
) -> SalvageSellPlan | None:
    """Walk descending bid levels to compute conservative FAK salvage proceeds."""
    if not bid_levels or shares_to_sell <= 0.0:
        return None
    rem = float(shares_to_sell)
    filled = 0.0
    gross = 0.0
    worst_px = 0.0
    for px, sz in sorted(bid_levels, key=lambda kv: -kv[0]):
        if not (math.isfinite(px) and math.isfinite(sz)) or px <= 0.0 or sz <= 0.0:
            continue
        net_lvl = px - polymarket_fee(px, fee_rate) - execution_buffer
        if net_lvl < min_acceptable_net_px:
            break
        take = min(rem, sz)
        filled += take
        gross += take * px
        worst_px = px
        rem -= take
        if rem <= 1e-9:
            break
    if filled < shares_to_sell * 0.50 or filled <= 0.0:
        return None
    avg_bid = gross / filled
    net_unit = avg_bid - polymarket_fee(avg_bid, fee_rate) - execution_buffer
    if net_unit < min_acceptable_net_px:
        return None
    min_lim = max(tick_size, round((worst_px - tick_size) / tick_size) * tick_size)
    return SalvageSellPlan(
        side="YES",  # overwritten by caller with actual held side
        shares=round(filled, 4),
        avg_bid=round(avg_bid, 5),
        min_limit_price=round(min_lim, 4),
        net_proceeds_usdc=round(filled * net_unit, 4),
        net_unit_price=round(net_unit, 5),
        expected_gain_vs_hold=0.0,
    )


def compute_causal_twap_state(
    *,
    open_ref: float,
    live_eff_px: float,
    known_twap_points: list[float],
    secs_left: float,
    sig_30m_1m: float,
    cl_lag_secs: float = 0.35,
) -> tuple[float, float, float, int]:
    """Compute causal final-60s TWAP mean, sigma, and signed z_v3 (matching ``forecast.rs``)."""
    n_known = min(59, max(0, len(known_twap_points)))
    # Unknown seconds in the final 60s are bounded by both secs_left and (60 - n_known)
    unknown = max(1, min(60 - n_known, int(math.ceil(max(secs_left, 0.5)))))
    if n_known > 0:
        known_sum = sum(known_twap_points[-n_known:])
        mean_final = (known_sum + unknown * live_eff_px) / float(n_known + unknown)
    else:
        mean_final = live_eff_px

    sig_sec = max(sig_30m_1m / math.sqrt(60.0), 1e-6)
    lag = max(0.0, min(5.0, cl_lag_secs))
    eff_unknown = min(60, int(math.ceil(unknown + lag)))
    var_factor = brownian_twap_variance_factor(eff_unknown)
    sigma_final = max(mean_final * sig_sec * math.sqrt(max(var_factor, 1e-6)), 1e-6)
    z_signed = (mean_final - open_ref) / sigma_final
    return mean_final, sigma_final, z_signed, n_known


class InPlayTailEngine:
    """Real-time, dual-switch In-Play evaluator (pure decision logic, zero I/O)."""

    def __init__(
        self,
        symbol: str,
        *,
        model: dict[str, Any] | None = None,
        config: InPlayTailConfig | None = None,
        fee_rate: float = 0.01,
    ) -> None:
        self.symbol = symbol.upper()
        self.model = model if model is not None else load_inplay_model(self.symbol)
        self.config = config or InPlayTailConfig()
        self.fee_rate = float(fee_rate)
        self._feat_buf = np.empty((1, len(INPLAY_CORE_FEATURES)), dtype=np.float32)
        self._triggered_slugs: set[str] = set()
        # Warm up LightGBM booster cache once at init so first live tick is ~25us
        _get_inplay_boosters(self.model)

    def has_triggered(self, slug: str) -> bool:
        return slug in self._triggered_slugs

    def mark_triggered(self, slug: str) -> None:
        self._triggered_slugs.add(slug)

    def evaluate(
        self,
        *,
        slug: str,
        window_start_ts: int,
        secs_left: float,
        open_ref: float | None,
        open_ref_reliable: bool,
        live_eff_px: float,
        known_twap_points: list[float],
        cl_lag_secs: float,
        spot: BarWindowArrays,
        perp: PerpWindowArrays,
        cross_spot: BarWindowArrays,
        cross_perp: PerpWindowArrays,
        up_asks: list[tuple[float, float]],
        up_bids: list[tuple[float, float]],
        down_asks: list[tuple[float, float]],
        down_bids: list[tuple[float, float]],
        fee_rate: float | None = None,
        min_shares: float = 5.0,
        tick_size: float = 0.01,
        available_cash: float = 1000.0,
        preopen_pos: InPlayPreOpenPosition | None = None,
        cross_open_ref: float | None = None,
        cross_live_eff_px: float | None = None,
    ) -> InPlayDecision:
        cfg = self.config
        fee = self.fee_rate if fee_rate is None else float(fee_rate)

        def _skip(
            reason: str,
            *,
            lead_side: Literal["YES", "NO"] = "YES",
            z_v3: float = 0.0,
            z_30m: float = 0.0,
            p_cl: float = 0.5,
            p_lgb: float = 0.5,
            p_fin: float = 0.5,
            rev_ask: float | None = None,
            hold_bid: float | None = None,
            ev: float | None = None,
            feat_us: float = 0.0,
            lgb_us: float = 0.0,
            n_known: int = 0,
            ref_px: float = live_eff_px,
        ) -> InPlayDecision:
            return InPlayDecision(
                action="SKIP",
                slug=slug,
                symbol=self.symbol,
                secs_left=round(secs_left, 3),
                lead_side=lead_side,
                z_v3=round(z_v3, 4),
                z_30m=round(z_30m, 4),
                p_cl_gauss=round(p_cl, 5),
                p_lgbm=round(p_lgb, 5),
                p_final=round(p_fin, 5),
                rev_ask=rev_ask,
                hold_bid=hold_bid,
                expected_ev=ev,
                salvage=None,
                snipe_fill=None,
                skip_reason=reason,
                feature_us=round(feat_us, 1),
                lgbm_us=round(lgb_us, 1),
                total_compute_us=round(feat_us + lgb_us, 1),
                known_twap_secs=n_known,
                reference_px=round(ref_px, 4),
                open_ref=round(open_ref or 0.0, 4),
                live_eff_px=round(live_eff_px, 4),
            )

        if not (cfg.enable_module_a or cfg.enable_module_b):
            return _skip("盘中双开关均已关闭")
        if slug in self._triggered_slugs:
            return _skip("本窗口已触发盘中动作(单窗口限1次)")
        if not (cfg.min_secs_left <= secs_left <= cfg.max_secs_left):
            return _skip("不在最后60秒盘中判断窗口")
        if not open_ref_reliable or open_ref is None or open_ref <= 0.0:
            return _skip("开盘基准价 open_ref 不可靠")
        if live_eff_px <= 0.0 or not math.isfinite(live_eff_px):
            return _skip("实时有效价无效")

        # 1. Fast O(1) feature extraction anchored strictly on Chainlink open_ref & live_eff_px
        feat_row, lead_up_spot, sig_30m_1m, feat_us = extract_inplay_features_fast(
            spot=spot,
            perp=perp,
            cross_spot=cross_spot,
            cross_perp=cross_perp,
            window_start_ts=window_start_ts,
            open_anchor_px=open_ref,
            live_eff_px=live_eff_px,
            cross_open_anchor_px=cross_open_ref,
            cross_live_eff_px=cross_live_eff_px,
            out_buf=self._feat_buf,
        )
        z_30m = float(feat_row[0, 0])

        # 2. Causal final-60s TWAP60 Brownian-bridge locking (forecast.rs / v3.rs)
        mean_final, _sigma_final, z_signed_cl, n_known = compute_causal_twap_state(
            open_ref=open_ref,
            live_eff_px=live_eff_px,
            known_twap_points=known_twap_points,
            secs_left=secs_left,
            sig_30m_1m=sig_30m_1m,
            cl_lag_secs=cl_lag_secs,
        )
        lead_up = z_signed_cl >= 0.0
        lead_side: Literal["YES", "NO"] = "YES" if lead_up else "NO"
        z_v3 = abs(z_signed_cl)
        p_cl_gauss = max(0.001, min(0.999, norm_cdf(z_v3)))

        # 3. LightGBM inference (~90us) + time-consistent log-odds residual fusion:
        # LGBM is trained at secs_left=60s (z_twap_t60); extract its pure residual over
        # norm_cdf(z_twap_t60) and scale by remaining Brownian uncertainty sqrt(secs_left / 60).
        p_lgbm_t60, lgb_us = predict_inplay_prob(self.model, feat_row)
        z_twap_t60 = float(feat_row[0, 6])
        p_base_t60 = max(0.001, min(0.999, norm_cdf(z_twap_t60)))
        lgbm_delta_logit = logit(p_lgbm_t60) - logit(p_base_t60)
        time_weight = math.sqrt(max(min(secs_left, 60.0), 1.0) / 60.0)
        p_lgbm = max(
            0.001,
            min(0.999, sigmoid(logit(p_cl_gauss) + time_weight * lgbm_delta_logit)),
        )

        # 4. Determine module eligibility (strictly mutually exclusive!)
        if preopen_pos is not None:
            if preopen_pos.side == lead_side:
                return _skip(
                    "开盘前持仓处于顺风，继续持有到期",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            if not cfg.enable_module_a:
                return _skip(
                    "模块A已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action: Literal["MODULE_A", "MODULE_B"] = "MODULE_A"
        else:
            if not cfg.enable_module_b:
                return _skip(
                    "模块B已关闭",
                    lead_side=lead_side,
                    z_v3=z_v3,
                    z_30m=z_30m,
                    p_cl=p_cl_gauss,
                    p_lgb=p_lgbm,
                    p_fin=p_cl_gauss,
                    feat_us=feat_us,
                    lgb_us=lgb_us,
                    n_known=n_known,
                    ref_px=mean_final,
                )
            target_action = "MODULE_B"

        # 5. Hard safety gates (v3.rs + 210-slug real CLOB audit)
        # 5a. Spot agrees with TWAP direction (prevent TWAP inertia trap!)
        spot_agrees = (live_eff_px > open_ref) if lead_up else (live_eff_px < open_ref)
        if not spot_agrees or (lead_up_spot != lead_up):
            return _skip(
                "现货与TWAP方向背离(防惯性骗炮)",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5b. Hard Chainlink z_v3 threshold (eliminates anchor-drift adverse selection)
        z_need = cfg.z_v3_60_30_min if secs_left > 30.0 else cfg.z_v3_30_5_min
        if z_v3 < z_need:
            return _skip(
                f"Chainlink z_v3={z_v3:.2f} < {z_need:.2f}",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=min(p_cl_gauss, p_lgbm),
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        # 5c. Asymmetric probability fusion:
        # LGBM residual may freely veto/downgrade (vol shock / pullback trap),
        # while upward upgrade over Chainlink Brownian-bridge is capped at max_lgbm_upgrade.
        if p_lgbm < p_cl_gauss:
            p_final = p_lgbm
        else:
            p_final = min(p_lgbm, min(0.995, p_cl_gauss + cfg.max_lgbm_upgrade))

        rev_asks = up_asks if lead_side == "YES" else down_asks
        hold_bids = down_bids if lead_side == "YES" else up_bids
        best_rev_ask = min((px for px, sz in rev_asks if sz > 0.0), default=None)
        best_hold_bid = max((px for px, sz in hold_bids if sz > 0.0), default=None)

        # 6. Evaluate Step 1 (Salvage old losing position for Module A)
        salvage_plan: SalvageSellPlan | None = None
        if target_action == "MODULE_A" and preopen_pos is not None and best_hold_bid is not None:
            p_hold_true = 1.0 - p_final
            min_salvage_net = p_hold_true + cfg.salvage_min_edge
            if best_hold_bid >= cfg.salvage_min_bid:
                plan = walk_orderbook_sell(
                    hold_bids,
                    shares_to_sell=preopen_pos.shares,
                    min_acceptable_net_px=min_salvage_net,
                    fee_rate=fee,
                    execution_buffer=cfg.execution_buffer,
                    tick_size=tick_size,
                )
                if plan is not None:
                    plan.side = preopen_pos.side
                    plan.expected_gain_vs_hold = round(
                        plan.shares * (plan.net_unit_price - p_hold_true), 4
                    )
                    salvage_plan = plan

        # 7. Evaluate Step 2 (Snipe / Flip buy on leading side)
        snipe_fill: OrderFill | None = None
        ev_final: float | None = None
        snipe_skip_reason: str | None = None

        if best_rev_ask is None:
            snipe_skip_reason = "反向盘口无卖盘深度"
        elif not (cfg.min_ask <= best_rev_ask <= cfg.max_ask):
            snipe_skip_reason = (
                f"卖一价 {best_rev_ask:.3f} 超出安全区间 [{cfg.min_ask:.2f},{cfg.max_ask:.2f}]"
            )
        elif (p_final - best_rev_ask) > cfg.max_divergence:
            snipe_skip_reason = (
                f"模型与盘口分歧过大 ({p_final:.3f}-{best_rev_ask:.3f}"
                f">{cfg.max_divergence:.2f} 防逆向选择)"
            )
        else:
            unit_top = all_in_unit_cost(best_rev_ask, fee, cfg.execution_buffer)
            if (1.0 - unit_top) < cfg.min_net:
                snipe_skip_reason = f"毛净利空间不足 ({1.0 - unit_top:.4f} < {cfg.min_net:.4f})"
            elif (p_final - unit_top) < cfg.min_ev:
                snipe_skip_reason = f"LGBM融合EV不足 ({p_final - unit_top:+.4f} < {cfg.min_ev:.4f})"
            else:
                target_usdc = min(cfg.snipe_stake_usdc, cfg.max_snipe_usdc)
                # Salvage cash becomes immediately reusable if Module A also sells old position
                eff_cash = available_cash + (
                    salvage_plan.net_proceeds_usdc if salvage_plan else 0.0
                )
                depth_levels = [
                    DepthLevel(price=px, size=sz)
                    for px, sz in rev_asks
                    if px <= best_rev_ask + 0.04 and sz > 0.0
                ]
                fill = walk_ask_depth(
                    depth_levels,
                    target_usdc=target_usdc,
                    min_shares=min_shares,
                    available_cash=eff_cash,
                    p_lead=p_final,
                    fee_rate=fee,
                    min_ev=cfg.min_ev,
                    max_ask=cfg.max_ask,
                    max_depth_fraction=0.50,
                    tick_buffer=tick_size,
                    execution_buffer=cfg.execution_buffer,
                )
                if fill is not None:
                    eff_unit = all_in_unit_cost(fill.avg_price, fee, cfg.execution_buffer)
                    if (1.0 - eff_unit) >= cfg.min_net:
                        snipe_fill = fill
                        ev_final = round(p_final - eff_unit, 5)
                    else:
                        snipe_skip_reason = "逐档扫盘后毛净利空间不足"
                else:
                    snipe_skip_reason = "逐档扫盘深度不足或滑点后EV不达标"

        if salvage_plan is None and snipe_fill is None:
            return _skip(
                snipe_skip_reason or "无可执行平仓或捡漏机会",
                lead_side=lead_side,
                z_v3=z_v3,
                z_30m=z_30m,
                p_cl=p_cl_gauss,
                p_lgb=p_lgbm,
                p_fin=p_final,
                rev_ask=best_rev_ask,
                hold_bid=best_hold_bid,
                ev=ev_final,
                feat_us=feat_us,
                lgb_us=lgb_us,
                n_known=n_known,
                ref_px=mean_final,
            )

        return InPlayDecision(
            action=target_action,
            slug=slug,
            symbol=self.symbol,
            secs_left=round(secs_left, 3),
            lead_side=lead_side,
            z_v3=round(z_v3, 4),
            z_30m=round(z_30m, 4),
            p_cl_gauss=round(p_cl_gauss, 5),
            p_lgbm=round(p_lgbm, 5),
            p_final=round(p_final, 5),
            rev_ask=best_rev_ask,
            hold_bid=best_hold_bid,
            expected_ev=ev_final,
            salvage=salvage_plan,
            snipe_fill=snipe_fill,
            skip_reason=None,
            feature_us=round(feat_us, 1),
            lgbm_us=round(lgb_us, 1),
            total_compute_us=round(feat_us + lgb_us, 1),
            known_twap_secs=n_known,
            reference_px=round(mean_final, 4),
            open_ref=round(open_ref, 4),
            live_eff_px=round(live_eff_px, 4),
        )


