"""Permanent Dynamic Portfolio Risk-Tiering & Capital Allocation Engine.

Governs all live strategies inside ``MultiStrategyService`` according to a strict,
deterministic 4-tier institutional risk framework:

1. **PROFIT** (盈利池):
   - Pool share (``allocated_budget_pct``) is dynamically weighted by percentage
     using confidence-shrunk performance score (ROI, win rate, drawdown penalty)
     anchored around each strategy's configured ``base_weight_pct``, capped at
     ``max_strategy_pct`` and normalized so active live allocations never exceed
     100% of wallet equity.
   - Bet sizing scales smoothly by percentage via ``risk_scale`` (capped by each
     strategy's own ``dynamic_max_risk_pct`` & liquidity caps).

2. **WARMUP** (观察期 / 新策略):
   - Strategies with fewer than ``min_trades_for_eval`` settled trades since their
     evaluation epoch retain their conservative configured ``base_weight_pct``
     (capped by ``warmup_max_pct``), while still protected by hard loss breakers.

3. **SMALL_LOSS** (小亏损 → 最小配额 + 最小下注保护):
   - Triggered when lifetime (since epoch) PnL, rolling recent-window PnL/ROI,
     or peak-to-trough drawdown crosses the small-loss threshold without hitting
     major-loss demotion.
   - Pool share is clamped down to the minimum operable floor (``small_loss_min_pct``,
     optionally floored to cover ``min_order_floor_usdc`` up to ``small_loss_max_pct``)
     and bet sizing is locked to ``MIN_FLOOR`` (``dynamic_min_clip_shares``).
   - Freed capital automatically flows to ``PROFIT`` strategies.

4. **DEMOTED_PAPER** (大亏损 → 自动降级纸盘):
   - Triggered when pool-relative loss, rolling ROI/PnL deterioration, deep
     drawdown, or consecutive loss streak breaches the major-loss circuit breaker.
   - Live pool share drops immediately to ``0.0%`` (freed capital reallocated to
     ``PROFIT`` strategies up to their caps; idle cash is NEVER forced into losing
     strategies).
   - Strategy is hot-switched to shadow paper mode in-process and persisted in
     SQLite so restarts remain paper-isolated until recovery/manual promotion.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RiskTier(StrEnum):
    """Canonical risk-control tier for a live-configured strategy."""

    PROFIT = "PROFIT"
    WARMUP = "WARMUP"
    SMALL_LOSS = "SMALL_LOSS"
    DEMOTED_PAPER = "DEMOTED_PAPER"
    ELIMINATED = "ELIMINATED"


_TIER_RANK: dict[RiskTier, int] = {
    RiskTier.ELIMINATED: -1,
    RiskTier.DEMOTED_PAPER: 0,
    RiskTier.SMALL_LOSS: 1,
    RiskTier.WARMUP: 2,
    RiskTier.PROFIT: 3,
}


class BetSizeMode(StrEnum):
    """Bet-sizing regime enforced by the portfolio risk allocator."""

    PERCENTAGE = "PERCENTAGE"
    MIN_FLOOR = "MIN_FLOOR"
    PAPER_ONLY = "PAPER_ONLY"
    ELIMINATED = "ELIMINATED"


class PortfolioRiskConfig(BaseModel):
    """Declarative configuration for the permanent portfolio risk-control engine."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    rebalance_interval_sec: float = Field(default=60.0, ge=5.0, le=3600.0)
    # Permanent cash buffer never allocated to live strategy pools (e.g. 0.30 = 30% reserve)
    cash_reserve_pct: float = Field(default=0.30, ge=0.0, le=0.80)
    # Asymmetric ratchet: downgrades & pool cuts apply immediately intraday, while tier
    # upgrades and pool expansions occur only during daily maintenance (06:00 UTC+8).
    upgrades_only_at_daily_maintenance: bool = True
    # Optional self-healing: allow SMALL_LOSS / WARMUP to recover back to PROFIT intraday
    # once net+rolling PnL turn positive (DEMOTED_PAPER remains strictly locked until 06:00).
    allow_intraday_small_loss_recovery: bool = False

    # Sample-size & rolling evaluation guards
    min_trades_for_eval: int = Field(default=3, ge=1, le=50)
    min_trades_for_demotion: int = Field(default=5, ge=2, le=100)
    rolling_window_trades: int = Field(default=10, ge=3, le=100)
    confidence_trades: int = Field(default=12, ge=3, le=200)

    # Tier 1: PROFIT percentage allocation & bet scaling
    min_profit_weight_pct: float = Field(default=0.08, ge=0.01, le=0.50)
    max_strategy_pct: float = Field(default=0.35, ge=0.10, le=0.90)
    warmup_max_pct: float = Field(default=0.08, ge=0.02, le=0.50)
    roi_score_weight: float = Field(default=2.5, ge=0.0, le=20.0)
    wr_score_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    dd_score_penalty: float = Field(default=1.5, ge=0.0, le=10.0)
    profit_risk_scale_min: float = Field(default=0.80, ge=0.25, le=1.0)
    profit_risk_scale_max: float = Field(default=1.15, ge=1.0, le=1.50)

    # Tier 2: SMALL_LOSS -> minimum quota & minimum bet floor
    small_loss_min_pct: float = Field(default=0.06, ge=0.01, le=0.25)
    small_loss_max_pct: float = Field(default=0.10, ge=0.02, le=0.30)
    min_order_floor_usdc: float = Field(default=5.25, ge=0.0, le=50.0)
    small_loss_min_usdc: float = Field(default=0.25, ge=0.0, le=100.0)
    small_loss_rolling_min_trades: int = Field(default=4, ge=2, le=50)
    small_loss_rolling_roi: float = Field(default=-0.02, ge=-0.50, le=0.0)
    small_loss_dd_pct: float = Field(default=0.12, ge=0.03, le=0.50)

    # Tier 3: MAJOR_LOSS -> automatic demotion to Shadow Paper
    major_loss_pool_pct: float = Field(default=0.25, ge=0.05, le=0.80)
    major_loss_min_usdc: float = Field(default=8.0, ge=1.0, le=500.0)
    major_loss_hard_usdc: float = Field(default=15.0, ge=2.0, le=1000.0)
    major_loss_rolling_roi: float = Field(default=-0.10, ge=-0.80, le=-0.01)
    major_loss_rolling_usdc: float = Field(default=6.0, ge=0.5, le=500.0)
    major_loss_dd_pct: float = Field(default=0.30, ge=0.08, le=0.90)
    max_consecutive_losses: int = Field(default=4, ge=2, le=20)
    # Ignore tiny dust partial-fill windows (e.g. 0.16sh / $0.11 IOC) when updating
    # consecutive_losses so a dime-sized residual fill cannot trigger 4L demotion.
    # Full cost/PnL/drawdown accounting still includes every window.
    dust_streak_min_cost_usdc: float = Field(default=0.50, ge=0.0, le=50.0)

    # Tier 4: ELIMINATED -> permanent removal with NO paper retention (ROI <= -100%)
    eliminate_pool_roi_pct: float = Field(default=-1.0, ge=-5.0, le=-0.10)
    eliminate_trade_roi_pct: float = Field(default=-1.0, ge=-5.0, le=-0.10)
    eliminate_min_trades: int = Field(default=3, ge=1, le=50)

    # Recovery / promotion policy (evaluated during daily maintenance when upgrades unlock)
    auto_promote_from_paper: bool = True
    recovery_min_paper_trades: int = Field(default=10, ge=3, le=200)
    recovery_min_paper_roi: float = Field(default=0.03, ge=0.0, le=0.50)

    # Hysteresis: prevent thrashing when a strategy is promoted back into probation
    probation_min_trades: int = Field(default=3, ge=1, le=50)

    # Telegram notifications on tier changes
    notify_tier_changes: bool = True


@dataclass(frozen=True, slots=True)
class StrategyPerformanceMetrics:
    """Realized performance snapshot for a single strategy since its evaluation epoch."""

    strategy_id: str
    label: str
    base_weight_pct: float
    trades: int = 0
    wins: int = 0
    losses: int = 0
    net_pnl: float = 0.0
    total_cost: float = 0.0
    peak_pnl: float = 0.0
    drawdown_usdc: float = 0.0
    rolling_trades: int = 0
    rolling_wins: int = 0
    rolling_losses: int = 0
    rolling_pnl: float = 0.0
    rolling_cost: float = 0.0
    consecutive_losses: int = 0
    # Optional paper recovery stats (populated while demoted)
    paper_trades_since_demotion: int = 0
    paper_wins_since_demotion: int = 0
    paper_losses_since_demotion: int = 0
    paper_pnl_since_demotion: float = 0.0
    paper_cost_since_demotion: float = 0.0
    # Optional per-strategy minimum operable USDC floor (e.g. SL-enabled 5sh + hedge headroom)
    min_operable_floor_usdc: float = 0.0

    @property
    def win_rate(self) -> float:
        return (self.wins / self.trades) if self.trades > 0 else 0.0

    @property
    def roi(self) -> float:
        return (self.net_pnl / self.total_cost) if self.total_cost > 1e-9 else 0.0

    @property
    def rolling_roi(self) -> float:
        return (
            (self.rolling_pnl / self.rolling_cost)
            if self.rolling_cost > 1e-9
            else 0.0
        )

    @property
    def paper_roi_since_demotion(self) -> float:
        return (
            (self.paper_pnl_since_demotion / self.paper_cost_since_demotion)
            if self.paper_cost_since_demotion > 1e-9
            else 0.0
        )


@dataclass(frozen=True, slots=True)
class PersistedRiskState:
    """Persisted risk state row loaded from SQLite ``strategy_risk_state``."""

    strategy_id: str
    tier: RiskTier
    allocated_budget_pct: float
    bet_size_mode: BetSizeMode
    risk_scale: float
    reason: str
    updated_at_utc: str
    demoted_at_utc: str | None = None
    evaluation_epoch_utc: str | None = None
    manual_override: str | None = None  # "FORCE_PAPER" | "PROBATION" | None
    paused: bool = False
    # Placeholder row written so a pause exists before the first risk evaluation.
    # ``evaluate_portfolio_risk`` ignores these rows when classifying tiers.
    control_only: bool = False
    # Operator pin in (0, max_strategy_pct]. None lets the allocator decide.
    # Rebalance upserts pass None and SQL keeps the stored pin.
    operator_quota_pct: float | None = None


@dataclass(frozen=True, slots=True)
class StrategyRiskDecision:
    """Computed real-time allocation & risk-tier directive for a single strategy."""

    strategy_id: str
    label: str
    previous_tier: RiskTier | None
    tier: RiskTier
    base_weight_pct: float
    allocated_budget_pct: float
    allocated_budget_usdc: float | None
    bet_size_mode: BetSizeMode
    risk_scale: float
    force_min_bet: bool
    demoted_to_paper: bool
    perf_score: float
    reason: str
    changed: bool
    demoted_at_utc: str | None
    evaluation_epoch_utc: str | None
    manual_override: str | None
    metrics: StrategyPerformanceMetrics
    # Operator pin. None means the allocator owns the share.
    operator_quota_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "label": self.label,
            "previous_tier": self.previous_tier.value if self.previous_tier else None,
            "tier": self.tier.value,
            "base_weight_pct": round(self.base_weight_pct, 6),
            "allocated_budget_pct": round(self.allocated_budget_pct, 6),
            "allocated_budget_usdc": (
                round(self.allocated_budget_usdc, 2)
                if self.allocated_budget_usdc is not None
                else None
            ),
            "bet_size_mode": self.bet_size_mode.value,
            "risk_scale": round(self.risk_scale, 4),
            "force_min_bet": self.force_min_bet,
            "demoted_to_paper": self.demoted_to_paper,
            "perf_score": round(self.perf_score, 4),
            "reason": self.reason,
            "changed": self.changed,
            "demoted_at_utc": self.demoted_at_utc,
            "evaluation_epoch_utc": self.evaluation_epoch_utc,
            "manual_override": self.manual_override,
            "operator_quota_pct": (
                None
                if self.operator_quota_pct is None
                else round(self.operator_quota_pct, 6)
            ),
            "trades": self.metrics.trades,
            "wins": self.metrics.wins,
            "losses": self.metrics.losses,
            "net_pnl": round(self.metrics.net_pnl, 4),
            "roi": round(self.metrics.roi, 6),
            "rolling_pnl": round(self.metrics.rolling_pnl, 4),
            "rolling_roi": round(self.metrics.rolling_roi, 6),
            "drawdown_usdc": round(self.metrics.drawdown_usdc, 4),
            "consecutive_losses": self.metrics.consecutive_losses,
        }


@dataclass(frozen=True, slots=True)
class PortfolioAllocationPlan:
    """Complete portfolio rebalance output across all live-configured strategies."""

    evaluated_at_utc: str
    wallet_equity_usdc: float | None
    decisions: dict[str, StrategyRiskDecision] = field(default_factory=dict)
    total_allocated_pct: float = 0.0
    idle_cash_pct: float = 0.0

    @property
    def tier_changes(self) -> list[StrategyRiskDecision]:
        return [d for d in self.decisions.values() if d.changed]


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _effective_small_loss_pct(
    base_weight_pct: float,
    wallet_equity_usdc: float | None,
    cfg: PortfolioRiskConfig,
    *,
    min_operable_floor_usdc: float = 0.0,
) -> float:
    """Compute minimum operable allocation share for a SMALL_LOSS strategy."""
    pct = cfg.small_loss_min_pct
    eff_floor = max(cfg.min_order_floor_usdc, max(0.0, float(min_operable_floor_usdc)))
    if wallet_equity_usdc is not None and wallet_equity_usdc > 1e-6 and eff_floor > 0:
        needed = eff_floor / wallet_equity_usdc
        # SL-enabled strategies need entry + hedge headroom so SMALL_LOSS stays tradeable
        eff_max = (
            max(cfg.small_loss_max_pct, min(base_weight_pct, needed))
            if min_operable_floor_usdc > cfg.min_order_floor_usdc + 1e-9
            else cfg.small_loss_max_pct
        )
        pct = max(pct, min(eff_max, needed))
    return min(max(0.01, base_weight_pct), pct)


def _reference_pool_usdc(
    base_weight_pct: float,
    wallet_equity_usdc: float | None,
    cfg: PortfolioRiskConfig,
) -> float:
    """Reference capital pool used to judge pool-relative loss & drawdown."""
    if wallet_equity_usdc is not None and wallet_equity_usdc > 0.0:
        return max(cfg.min_order_floor_usdc, wallet_equity_usdc * max(base_weight_pct, 0.05))
    # Safe fallback when live wallet balance is not yet synced
    return max(10.0, 100.0 * max(base_weight_pct, 0.05))


def _check_eliminated(
    m: StrategyPerformanceMetrics,
    ref_pool: float,
    cfg: PortfolioRiskConfig,
) -> str | None:
    """Return a breach reason if strategy hit permanent elimination (<= -100% ROI, no paper).

    Note: on binary options every single losing trade has ``payout = 0`` (trade ROI = -100%),
    so trade-level ROI alone would falsely kill a strategy after 3 small losses (-35% of pool).
    We therefore enforce ``pool_roi <= eliminate_pool_roi_pct`` (default -100% of allocated
    capital pool) as the true capital wipeout rule, and only apply ``eliminate_trade_roi_pct``
    once cumulative deployed cost is at least ``ref_pool`` (so total loss >= 100% of pool).
    """
    if ref_pool > 1e-6 and (m.net_pnl / ref_pool) <= cfg.eliminate_pool_roi_pct + 1e-9:
        pool_roi_pct = (m.net_pnl / ref_pool) * 100.0
        elim_pct = cfg.eliminate_pool_roi_pct * 100.0
        return (
            f"eliminated_pool_wipeout(pnl=${m.net_pnl:.2f}, "
            f"pool_roi={pool_roi_pct:.1f}% <= {elim_pct:.0f}%)"
        )
    if (
        m.trades >= cfg.eliminate_min_trades
        and m.total_cost >= max(ref_pool, 1e-6)
        and m.roi <= cfg.eliminate_trade_roi_pct + 1e-9
    ):
        return (
            f"eliminated_roi_breach(trades={m.trades}, "
            f"roi={m.roi * 100:.1f}% <= {cfg.eliminate_trade_roi_pct * 100:.0f}%)"
        )
    return None


def _check_major_loss(
    m: StrategyPerformanceMetrics,
    ref_pool: float,
    cfg: PortfolioRiskConfig,
) -> str | None:
    """Return a non-empty breach reason if strategy meets MAJOR_LOSS demotion criteria."""
    # 1. Hard absolute loss breaker (applies regardless of trade count)
    if m.net_pnl <= -cfg.major_loss_hard_usdc:
        return (
            f"hard_loss_breach(pnl=${m.net_pnl:.2f} <= -${cfg.major_loss_hard_usdc:.2f})"
        )

    # 2. Pool-relative cumulative loss breaker (floored by major_loss_min_usdc)
    pool_loss_limit = max(cfg.major_loss_min_usdc, ref_pool * cfg.major_loss_pool_pct)
    if m.net_pnl <= -pool_loss_limit:
        return (
            f"pool_loss_breach(pnl=${m.net_pnl:.2f} <= -${pool_loss_limit:.2f}, "
            f"ref_pool=${ref_pool:.2f})"
        )

    # 3. Sample-guarded rolling / drawdown / losing-streak breakers
    if m.trades >= cfg.min_trades_for_demotion:
        if (
            m.rolling_trades >= cfg.min_trades_for_demotion
            and m.rolling_roi <= cfg.major_loss_rolling_roi
            and m.rolling_pnl <= -cfg.major_loss_rolling_usdc
        ):
            return (
                f"rolling_deterioration(last{m.rolling_trades}_roi={m.rolling_roi * 100:.1f}% "
                f"<= {cfg.major_loss_rolling_roi * 100:.1f}%, pnl=${m.rolling_pnl:.2f})"
            )

        dd_limit = max(cfg.major_loss_min_usdc, ref_pool * cfg.major_loss_dd_pct)
        if m.drawdown_usdc >= dd_limit and (m.net_pnl < 0.0 or m.rolling_pnl < 0.0):
            return (
                f"deep_drawdown(dd=${m.drawdown_usdc:.2f} >= ${dd_limit:.2f}, "
                f"pnl=${m.net_pnl:.2f})"
            )

        if m.consecutive_losses >= cfg.max_consecutive_losses and (
            m.net_pnl < 0.0 or m.rolling_pnl < -cfg.small_loss_min_usdc
        ):
            return (
                f"loss_streak({m.consecutive_losses}L >= {cfg.max_consecutive_losses}L, "
                f"rolling_pnl=${m.rolling_pnl:.2f})"
            )

    return None


def _check_small_loss(
    m: StrategyPerformanceMetrics,
    ref_pool: float,
    cfg: PortfolioRiskConfig,
) -> str | None:
    """Return a non-empty reason if strategy should be clamped to SMALL_LOSS min quota."""
    if m.net_pnl <= -cfg.small_loss_min_usdc:
        return f"net_small_loss(pnl=${m.net_pnl:.2f}, roi={m.roi * 100:.1f}%)"

    if (
        m.rolling_trades >= cfg.small_loss_rolling_min_trades
        and m.rolling_pnl <= -cfg.small_loss_min_usdc
        and m.rolling_roi <= cfg.small_loss_rolling_roi
    ):
        return (
            f"rolling_small_loss(last{m.rolling_trades}_pnl=${m.rolling_pnl:.2f}, "
            f"roi={m.rolling_roi * 100:.1f}%)"
        )

    dd_limit = max(2.0, ref_pool * cfg.small_loss_dd_pct)
    if m.trades >= cfg.min_trades_for_eval and m.drawdown_usdc >= dd_limit and m.rolling_pnl < 0.0:
        return f"drawdown_caution(dd=${m.drawdown_usdc:.2f} >= ${dd_limit:.2f})"

    return None


def _compute_profit_score_and_risk_scale(
    m: StrategyPerformanceMetrics,
    ref_pool: float,
    cfg: PortfolioRiskConfig,
) -> tuple[float, float]:
    """Compute confidence-shrunk (perf_score, risk_scale) for a PROFIT strategy."""
    conf = min(1.0, m.trades / max(1.0, float(cfg.confidence_trades)))
    dd_pct = (m.drawdown_usdc / ref_pool) if ref_pool > 1e-9 else 0.0

    raw_edge = (
        m.roi * cfg.roi_score_weight
        + (m.win_rate - 0.80) * cfg.wr_score_weight
        - dd_pct * cfg.dd_score_penalty
    )
    perf_score = 1.0 + conf * _clamp(raw_edge, -0.40, 0.60)
    perf_score = _clamp(perf_score, 0.60, 1.60)

    # Bet-sizing percentage scale anchored at 1.0, smoothly scaled by confidence & ROI
    raw_scale = 0.90 + conf * (m.roi * 1.8 - dd_pct * 0.5)
    risk_scale = _clamp(raw_scale, cfg.profit_risk_scale_min, cfg.profit_risk_scale_max)
    return (perf_score, risk_scale)


def _distribute_capped_weights(
    raw_weights: dict[str, float],
    total_budget: float,
    min_cap: float,
    max_cap: float,
) -> dict[str, float]:
    """Proportionally distribute ``total_budget`` across keys respecting ``[min_cap, max_cap]``.

    Never exceeds ``total_budget``; if every strategy hits ``max_cap``, excess capital
    remains safely unallocated in the wallet rather than over-concentrating any strategy.
    """
    if not raw_weights or total_budget <= 1e-9:
        return {k: 0.0 for k in raw_weights}

    remaining_keys = list(raw_weights.keys())
    alloc: dict[str, float] = {}
    remaining_budget = total_budget

    # Iterative water-filling for upper/lower bounds
    for _ in range(len(raw_weights) + 2):
        if not remaining_keys or remaining_budget <= 1e-9:
            break
        w_sum = sum(max(1e-9, raw_weights[k]) for k in remaining_keys)
        locked_any = False
        next_remaining: list[str] = []
        for k in remaining_keys:
            share = remaining_budget * (max(1e-9, raw_weights[k]) / w_sum)
            if share > max_cap + 1e-9:
                alloc[k] = max_cap
                remaining_budget -= max_cap
                locked_any = True
            else:
                next_remaining.append(k)
        if not locked_any:
            # Check lower bound only when remaining_budget can satisfy min_cap
            if remaining_budget >= min_cap * len(next_remaining) - 1e-9:
                below = [
                    k
                    for k in next_remaining
                    if remaining_budget * (max(1e-9, raw_weights[k]) / w_sum) < min_cap - 1e-9
                ]
                if below:
                    for k in below:
                        alloc[k] = min_cap
                        remaining_budget -= min_cap
                    remaining_keys = [k for k in next_remaining if k not in alloc]
                    continue
            for k in next_remaining:
                alloc[k] = remaining_budget * (max(1e-9, raw_weights[k]) / w_sum)
            remaining_budget = 0.0
            remaining_keys = []
            break
        remaining_keys = next_remaining

    for k in raw_weights:
        alloc.setdefault(k, 0.0)
    return alloc


def _operator_quota_pin(
    prev: PersistedRiskState | None,
    placeholder: float | None,
) -> float | None:
    """Return a positive operator pin from a real row, or from a pause placeholder."""
    raw = getattr(prev, "operator_quota_pct", None) if prev is not None else None
    if raw is None:
        raw = placeholder
    if raw is None:
        return None
    value = float(raw)
    if value <= 0.0:
        return None
    return value


def _fit_operator_quotas(
    decisions: dict[str, StrategyRiskDecision],
    max_deployable_pct: float,
    wallet_equity_usdc: float | None,
) -> dict[str, StrategyRiskDecision]:
    """Keep operator pins inside the cash reserve.

    Unpinned positive books shrink first. Pins are scaled only when they alone
    exceed the deployable cap. The stored pin on the decision is left unchanged.
    """
    if not decisions or max_deployable_pct <= 0.0:
        return decisions
    positive = {
        sid: dec.allocated_budget_pct
        for sid, dec in decisions.items()
        if dec.allocated_budget_pct > 0.0
    }
    if sum(positive.values()) <= max_deployable_pct + 1e-9:
        return decisions
    pinned = {
        sid: pct
        for sid, pct in positive.items()
        if decisions[sid].operator_quota_pct is not None
    }
    unpinned = {sid: pct for sid, pct in positive.items() if sid not in pinned}
    pin_sum = sum(pinned.values())
    unpin_sum = sum(unpinned.values())
    scaled = dict(positive)
    if pin_sum > max_deployable_pct + 1e-9 and pin_sum > 1e-12:
        scale = max_deployable_pct / pin_sum
        for sid, pct in pinned.items():
            scaled[sid] = pct * scale
        for sid in unpinned:
            scaled[sid] = 0.0
    elif unpin_sum > 1e-12:
        remain = max(0.0, max_deployable_pct - pin_sum)
        scale = remain / unpin_sum
        for sid, pct in unpinned.items():
            scaled[sid] = pct * scale
    out = dict(decisions)
    for sid, raw in scaled.items():
        new_pct = round(max(0.0, raw), 6)
        old = out[sid]
        if abs(new_pct - old.allocated_budget_pct) <= 1e-9:
            continue
        usdc = (
            wallet_equity_usdc * new_pct
            if wallet_equity_usdc is not None and wallet_equity_usdc > 0.0
            else None
        )
        out[sid] = replace(
            old,
            allocated_budget_pct=new_pct,
            allocated_budget_usdc=usdc,
        )
    return out


def evaluate_portfolio_risk(
    metrics_list: list[StrategyPerformanceMetrics],
    *,
    previous_states: dict[str, PersistedRiskState] | None = None,
    wallet_equity_usdc: float | None = None,
    config: PortfolioRiskConfig | None = None,
    now_utc: str | None = None,
    allow_upgrades: bool = True,
) -> PortfolioAllocationPlan:
    """Evaluate all live-configured strategies and produce a normalized allocation plan.

    Guarantees:
    - ``sum(d.allocated_budget_pct for d in plan.decisions.values()) <= 1.0 + 1e-9``
    - Every ``DEMOTED_PAPER`` strategy gets ``allocated_budget_pct == 0.0`` and
      ``demoted_to_paper == True``.
    - Every ``SMALL_LOSS`` strategy gets minimum quota + ``force_min_bet == True``.
    - Freed capital from ``SMALL_LOSS`` and ``DEMOTED_PAPER`` strategies flows ONLY to
      ``PROFIT`` strategies (capped at ``config.max_strategy_pct``), never into losing
      or warmup strategies.
    """
    cfg = config or PortfolioRiskConfig()
    raw_prev = previous_states or {}
    # A pause recorded before any real tier must not pin WARMUP across the ratchet.
    # Its operator quota is still honored, otherwise a pin written before the first
    # evaluation would be ignored or would freeze the tier at WARMUP.
    prev_map: dict[str, PersistedRiskState] = {}
    placeholder_pins: dict[str, float] = {}
    for sid, st in raw_prev.items():
        pin = getattr(st, "operator_quota_pct", None)
        if getattr(st, "control_only", False):
            if pin is not None and float(pin) > 0.0:
                placeholder_pins[sid] = float(pin)
            continue
        prev_map[sid] = st
    ts_now = now_utc or datetime.now(UTC).isoformat()
    upgrades_allowed = bool(allow_upgrades or not cfg.upgrades_only_at_daily_maintenance)
    max_deployable_pct = max(0.0, min(1.0, 1.0 - float(cfg.cash_reserve_pct)))

    # Pass 1: Classify every strategy into its tier
    classified: dict[
        str, tuple[RiskTier, str, float, float, str | None, str | None, str | None]
    ] = {}
    # tuple = (tier, reason, perf_score, risk_scale, demoted_at, eval_epoch, manual_override)

    for m in metrics_list:
        prev = prev_map.get(m.strategy_id)
        prev_tier = prev.tier if prev is not None else None
        eval_epoch = prev.evaluation_epoch_utc if prev is not None else None
        manual_override = prev.manual_override if prev is not None else None
        demoted_at = prev.demoted_at_utc if prev is not None else None
        ref_pool = _reference_pool_usdc(m.base_weight_pct, wallet_equity_usdc, cfg)

        # Permanently eliminated: never auto-promoted and never retained in paper
        if prev_tier == RiskTier.ELIMINATED:
            classified[m.strategy_id] = (
                RiskTier.ELIMINATED,
                prev.reason if prev is not None else "eliminated_permanent",
                0.0,
                0.0,
                demoted_at or ts_now,
                eval_epoch,
                manual_override,
            )
            continue

        # Manual hard paper lock
        if manual_override == "FORCE_PAPER":
            classified[m.strategy_id] = (
                RiskTier.DEMOTED_PAPER,
                "manual_force_paper",
                0.0,
                0.0,
                demoted_at or ts_now,
                eval_epoch,
                manual_override,
            )
            continue

        # Check permanent elimination (<= -100% pool/trade ROI) before paper demotion
        elim_reason = _check_eliminated(m, ref_pool, cfg)
        if elim_reason is not None:
            classified[m.strategy_id] = (
                RiskTier.ELIMINATED,
                elim_reason,
                0.0,
                0.0,
                ts_now,
                eval_epoch,
                None,
            )
            continue

        # Already demoted to paper: sticky intraday; eligible for probation upgrade at daily 06:00
        if prev_tier == RiskTier.DEMOTED_PAPER:
            paper_qualified = (
                cfg.auto_promote_from_paper
                and m.paper_trades_since_demotion >= cfg.recovery_min_paper_trades
                and m.paper_pnl_since_demotion > 0.0
                and m.paper_roi_since_demotion >= cfg.recovery_min_paper_roi
            )
            if paper_qualified and upgrades_allowed:
                classified[m.strategy_id] = (
                    RiskTier.SMALL_LOSS,
                    (
                        f"paper_recovery_probation({m.paper_wins_since_demotion}W/"
                        f"{m.paper_losses_since_demotion}L, "
                        f"roi={m.paper_roi_since_demotion * 100:+.1f}%)"
                    ),
                    0.5,
                    0.5,
                    None,
                    ts_now,  # Reset live evaluation epoch on recovery
                    "PROBATION",
                )
            else:
                base_reason = prev.reason if prev is not None else "demoted_paper_sticky"
                if (
                    paper_qualified
                    and not upgrades_allowed
                    and "[upgrade_at_06:00]" not in base_reason
                ):
                    base_reason = f"{base_reason} [upgrade_at_06:00]"
                classified[m.strategy_id] = (
                    RiskTier.DEMOTED_PAPER,
                    base_reason,
                    0.0,
                    0.0,
                    demoted_at or ts_now,
                    eval_epoch,
                    manual_override,
                )
            continue

        # Check major loss first (even during warmup/probation for catastrophic loss)
        major_reason = _check_major_loss(m, ref_pool, cfg)
        if major_reason is not None:
            classified[m.strategy_id] = (
                RiskTier.DEMOTED_PAPER,
                major_reason,
                0.0,
                0.0,
                ts_now,
                eval_epoch,
                None,
            )
            continue

        # Check small loss
        small_reason = _check_small_loss(m, ref_pool, cfg)
        if small_reason is not None:
            classified[m.strategy_id] = (
                RiskTier.SMALL_LOSS,
                small_reason,
                0.5,
                0.5,
                None,
                eval_epoch,
                manual_override,
            )
            continue

        # Post-promotion probation: stay at minimum quota until fresh profitable trades accumulate
        if manual_override == "PROBATION" and m.trades < cfg.probation_min_trades:
            classified[m.strategy_id] = (
                RiskTier.SMALL_LOSS,
                f"probation_min_quota({m.trades}/{cfg.probation_min_trades}_trades)",
                0.5,
                0.5,
                None,
                eval_epoch,
                "PROBATION",
            )
            continue

        # New / low-sample strategy warmup
        if m.trades < cfg.min_trades_for_eval:
            classified[m.strategy_id] = (
                RiskTier.WARMUP,
                f"warmup_sample({m.trades}/{cfg.min_trades_for_eval}_trades)",
                1.0,
                1.0,
                None,
                eval_epoch,
                None,
            )
            continue

        # Tier 1: PROFIT
        perf_score, risk_scale = _compute_profit_score_and_risk_scale(m, ref_pool, cfg)
        classified[m.strategy_id] = (
            RiskTier.PROFIT,
            (
                f"profit_dynamic(roi={m.roi * 100:+.1f}%, "
                f"wr={m.win_rate * 100:.0f}%, score={perf_score:.2f}x)"
            ),
            perf_score,
            risk_scale,
            None,
            eval_epoch,
            None,  # Probation graduated!
        )

    # Pass 1b: Asymmetric intraday ratchet — block tier upgrades outside daily maintenance
    intraday_recovered_sids: set[str] = set()
    if not upgrades_allowed:
        for m in metrics_list:
            prev = prev_map.get(m.strategy_id)
            if prev is None:
                continue
            tier, reason, perf_score, risk_scale, demoted_at, eval_epoch, manual_ov = classified[
                m.strategy_id
            ]
            if _TIER_RANK[tier] > _TIER_RANK[prev.tier]:
                can_self_heal = (
                    cfg.allow_intraday_small_loss_recovery
                    and prev.tier in (RiskTier.SMALL_LOSS, RiskTier.WARMUP)
                    and tier == RiskTier.PROFIT
                    and m.trades >= cfg.min_trades_for_eval
                    and m.net_pnl > 0.0
                    and m.rolling_pnl > 0.0
                )
                if can_self_heal:
                    intraday_recovered_sids.add(m.strategy_id)
                    continue
                held_reason = prev.reason or f"held_{prev.tier.value.lower()}"
                if "[upgrade_at_06:00]" not in held_reason:
                    held_reason = f"{held_reason} [upgrade_at_06:00]"
                held_score = (
                    0.5
                    if prev.tier == RiskTier.SMALL_LOSS
                    else (1.0 if prev.tier == RiskTier.WARMUP else 0.0)
                )
                held_scale = held_score
                classified[m.strategy_id] = (
                    prev.tier,
                    held_reason,
                    held_score,
                    held_scale,
                    prev.demoted_at_utc,
                    prev.evaluation_epoch_utc,
                    prev.manual_override,
                )

    # Pass 2: Allocate fixed/minimum quotas for WARMUP and SMALL_LOSS first
    fixed_allocs: dict[str, float] = {}
    profit_raw_weights: dict[str, float] = {}

    for m in metrics_list:
        tier, _, perf_score, _, _, _, _ = classified[m.strategy_id]
        if tier in (RiskTier.DEMOTED_PAPER, RiskTier.ELIMINATED):
            fixed_allocs[m.strategy_id] = 0.0
        elif tier == RiskTier.SMALL_LOSS:
            fixed_allocs[m.strategy_id] = _effective_small_loss_pct(
                m.base_weight_pct,
                wallet_equity_usdc,
                cfg,
                min_operable_floor_usdc=m.min_operable_floor_usdc,
            )
        elif tier == RiskTier.WARMUP:
            warmup_pct = cfg.warmup_max_pct
            if (
                wallet_equity_usdc is not None
                and wallet_equity_usdc > 1e-6
                and m.min_operable_floor_usdc > 0.0
            ):
                warmup_pct = max(warmup_pct, m.min_operable_floor_usdc / wallet_equity_usdc)
            fixed_allocs[m.strategy_id] = min(m.base_weight_pct, warmup_pct)
        else:
            profit_raw_weights[m.strategy_id] = max(0.01, m.base_weight_pct) * perf_score

    # Safety normalization if fixed (SMALL_LOSS + WARMUP) alone exceeded max deployable budget
    fixed_sum = sum(fixed_allocs.values())
    if fixed_sum > max_deployable_pct and fixed_sum > 1e-12:
        scale = max_deployable_pct / fixed_sum
        fixed_allocs = {k: v * scale for k, v in fixed_allocs.items()}
        fixed_sum = max_deployable_pct

    # Pass 3: Distribute remaining live deployable budget (<= 1 - cash_reserve_pct) among PROFIT
    profit_pool_budget = max(0.0, max_deployable_pct - fixed_sum)
    profit_allocs = _distribute_capped_weights(
        profit_raw_weights,
        total_budget=profit_pool_budget,
        min_cap=cfg.min_profit_weight_pct,
        max_cap=cfg.max_strategy_pct,
    )

    # Pass 4: Assemble final decisions (intraday ratchet caps pool expansions until 06:00)
    decisions: dict[str, StrategyRiskDecision] = {}
    for m in metrics_list:
        tier, reason, perf_score, risk_scale, demoted_at, eval_epoch, manual_ov = classified[
            m.strategy_id
        ]
        prev = prev_map.get(m.strategy_id)
        prev_tier = prev.tier if prev is not None else None
        pct = (
            profit_allocs[m.strategy_id]
            if tier == RiskTier.PROFIT
            else fixed_allocs[m.strategy_id]
        )
        if (
            not upgrades_allowed
            and prev is not None
            and prev.allocated_budget_pct > 0.0
            and tier not in (RiskTier.DEMOTED_PAPER, RiskTier.ELIMINATED)
            and m.strategy_id not in intraday_recovered_sids
        ):
            floor_pct = (
                min(m.base_weight_pct, m.min_operable_floor_usdc / wallet_equity_usdc)
                if (
                    m.min_operable_floor_usdc > 0.0
                    and wallet_equity_usdc is not None
                    and wallet_equity_usdc > 1e-6
                )
                else 0.0
            )
            pct = min(pct, max(prev.allocated_budget_pct, floor_pct))
        pct = round(max(0.0, min(max_deployable_pct, pct)), 6)
        pin: float | None = None
        if tier not in (RiskTier.DEMOTED_PAPER, RiskTier.ELIMINATED):
            raw_pin = _operator_quota_pin(prev, placeholder_pins.get(m.strategy_id))
            if raw_pin is not None:
                cap = min(float(cfg.max_strategy_pct), max_deployable_pct)
                pin = round(min(raw_pin, cap), 6)
                if pin > 0.0:
                    pct = pin
                else:
                    pin = None

        if tier == RiskTier.ELIMINATED:
            bet_mode = BetSizeMode.ELIMINATED
            force_min = True
            demoted = False
        elif tier == RiskTier.DEMOTED_PAPER:
            bet_mode = BetSizeMode.PAPER_ONLY
            force_min = True
            demoted = True
        elif tier == RiskTier.SMALL_LOSS:
            bet_mode = BetSizeMode.MIN_FLOOR
            force_min = True
            demoted = False
        else:
            bet_mode = BetSizeMode.PERCENTAGE
            force_min = False
            demoted = False

        usdc = (
            wallet_equity_usdc * pct
            if wallet_equity_usdc is not None and wallet_equity_usdc > 0.0
            else None
        )
        changed = prev_tier is not None and prev_tier != tier

        decisions[m.strategy_id] = StrategyRiskDecision(
            strategy_id=m.strategy_id,
            label=m.label,
            previous_tier=prev_tier,
            tier=tier,
            base_weight_pct=m.base_weight_pct,
            allocated_budget_pct=pct,
            allocated_budget_usdc=usdc,
            bet_size_mode=bet_mode,
            risk_scale=risk_scale,
            force_min_bet=force_min,
            demoted_to_paper=demoted,
            perf_score=perf_score,
            reason=reason,
            changed=changed,
            demoted_at_utc=demoted_at,
            evaluation_epoch_utc=eval_epoch,
            manual_override=manual_ov,
            metrics=m,
            operator_quota_pct=pin,
        )

    decisions = _fit_operator_quotas(decisions, max_deployable_pct, wallet_equity_usdc)
    total_pct = min(
        max_deployable_pct,
        round(sum(dec.allocated_budget_pct for dec in decisions.values()), 6),
    )
    return PortfolioAllocationPlan(
        evaluated_at_utc=ts_now,
        wallet_equity_usdc=wallet_equity_usdc,
        decisions=decisions,
        total_allocated_pct=total_pct,
        idle_cash_pct=max(cfg.cash_reserve_pct, round(1.0 - total_pct, 6)),
    )


def format_tier_badge(tier: RiskTier) -> str:
    """Compact Chinese + emoji badge for Telegram cards and CLI status tables."""
    if tier == RiskTier.PROFIT:
        return "🟢盈利"
    if tier == RiskTier.WARMUP:
        return "⚪观察"
    if tier == RiskTier.SMALL_LOSS:
        return "🟡最小池"
    return "🔻纸盘降级"


__all__ = [
    "BetSizeMode",
    "PersistedRiskState",
    "PortfolioAllocationPlan",
    "PortfolioRiskConfig",
    "RiskTier",
    "StrategyPerformanceMetrics",
    "StrategyRiskDecision",
    "evaluate_portfolio_risk",
    "format_tier_badge",
]
