"""Tests for permanent dynamic portfolio risk-tiering, allocation, and paper demotion."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.model import StrategyId

from poly_mm.config import BuyOnlyMMConfig, StrategyParams
from poly_mm.risk_allocator import (
    BetSizeMode,
    PersistedRiskState,
    PortfolioRiskConfig,
    RiskTier,
    StrategyPerformanceMetrics,
    evaluate_portfolio_risk,
)
from poly_mm.service import (
    load_service_manifest,
)
from poly_mm.sizing import compute_dynamic_sizing
from poly_mm.state_machine import BookTop, OrderIntent, PlaceMakerBid, PlaceTakerBuy
from poly_mm.storage import TradeStore
from poly_mm.strategy import BuyOnlyFavoriteMMStrategy, _WindowContext
from poly_mm.telegram import format_risk_allocation_card, format_risk_tier_change_alert


def _make_metrics(
    sid: str,
    *,
    label: str | None = None,
    base_pct: float = 0.30,
    trades: int = 10,
    wins: int = 9,
    losses: int = 1,
    net_pnl: float = 10.0,
    total_cost: float = 100.0,
    drawdown_usdc: float = 0.0,
    rolling_trades: int | None = None,
    rolling_pnl: float | None = None,
    rolling_cost: float | None = None,
    consecutive_losses: int = 0,
    paper_trades: int = 0,
    paper_wins: int = 0,
    paper_losses: int = 0,
    paper_pnl: float = 0.0,
    paper_cost: float = 0.0,
) -> StrategyPerformanceMetrics:
    rt = trades if rolling_trades is None else rolling_trades
    rp = net_pnl if rolling_pnl is None else rolling_pnl
    rc = total_cost if rolling_cost is None else rolling_cost
    return StrategyPerformanceMetrics(
        strategy_id=sid,
        label=label or sid,
        base_weight_pct=base_pct,
        trades=trades,
        wins=wins,
        losses=losses,
        net_pnl=net_pnl,
        total_cost=total_cost,
        peak_pnl=max(0.0, net_pnl + drawdown_usdc),
        drawdown_usdc=drawdown_usdc,
        rolling_trades=rt,
        rolling_wins=wins if rolling_trades is None else max(0, rt - losses),
        rolling_losses=losses if rolling_trades is None else min(rt, losses),
        rolling_pnl=rp,
        rolling_cost=rc,
        consecutive_losses=consecutive_losses,
        paper_trades_since_demotion=paper_trades,
        paper_wins_since_demotion=paper_wins,
        paper_losses_since_demotion=paper_losses,
        paper_pnl_since_demotion=paper_pnl,
        paper_cost_since_demotion=paper_cost,
    )


def test_profit_percentage_allocation_and_warmup_protection() -> None:
    """Profitable strategies split pool by performance %; 0-trade strategies stay WARMUP."""
    metrics = [
        _make_metrics(
            "POLY-PURE-BTC15M",
            label="Pure-15m-FLB",
            base_pct=0.38,
            trades=19,
            wins=17,
            losses=2,
            net_pnl=15.21,
            total_cost=220.0,
            drawdown_usdc=0.0,
        ),
        _make_metrics(
            "POLY-HAR-BTC60M",
            label="HAR-MR-1h",
            base_pct=0.30,
            trades=5,
            wins=5,
            losses=0,
            net_pnl=12.57,
            total_cost=32.66,
            drawdown_usdc=0.0,
        ),
        _make_metrics(
            "POLY-PURE-BTC5M-L1",
            label="Pure-5m-L0",
            base_pct=0.11,
            trades=26,
            wins=23,
            losses=3,
            net_pnl=1.47,
            total_cost=115.0,
            drawdown_usdc=0.5,
        ),
        _make_metrics(
            "POLY-TWAP-END-15M",
            base_pct=0.07,
            trades=0,
            wins=0,
            losses=0,
            net_pnl=0.0,
            total_cost=0.0,
        ),
        _make_metrics(
            "POLY-TWAP-END-1H",
            base_pct=0.07,
            trades=0,
            wins=0,
            losses=0,
            net_pnl=0.0,
            total_cost=0.0,
        ),
        _make_metrics(
            "POLY-TWAP-END-4H",
            base_pct=0.07,
            trades=0,
            wins=0,
            losses=0,
            net_pnl=0.0,
            total_cost=0.0,
        ),
    ]
    plan = evaluate_portfolio_risk(metrics, wallet_equity_usdc=96.80)

    # Permanent 30% cash reserve -> max deployable live allocation is 70%
    assert plan.total_allocated_pct == pytest.approx(0.70, abs=1e-4)
    assert plan.idle_cash_pct == pytest.approx(0.30, abs=1e-4)
    assert plan.decisions["POLY-PURE-BTC15M"].tier == RiskTier.PROFIT
    assert plan.decisions["POLY-HAR-BTC60M"].tier == RiskTier.PROFIT
    assert plan.decisions["POLY-PURE-BTC5M-L1"].tier == RiskTier.PROFIT
    assert plan.decisions["POLY-TWAP-END-15M"].tier == RiskTier.WARMUP
    assert plan.decisions["POLY-TWAP-END-15M"].allocated_budget_pct == pytest.approx(0.07)

    # Strong ROI strategy (HAR-MR-1h) gets higher risk_scale than weak 5m; single cap <= 35%
    assert (
        plan.decisions["POLY-HAR-BTC60M"].risk_scale
        > plan.decisions["POLY-PURE-BTC5M-L1"].risk_scale
    )
    assert all(d.allocated_budget_pct <= 0.35 + 1e-6 for d in plan.decisions.values())


def test_small_loss_clamps_to_minimum_quota_and_min_bet_floor() -> None:
    """Small loss shrinks pool to minimum operable floor and locks bet size to MIN_FLOOR."""
    metrics = [
        _make_metrics(
            "S_WIN1", base_pct=0.45, trades=15, wins=14, losses=1, net_pnl=18.0, total_cost=180.0
        ),
        _make_metrics(
            "S_WIN2", base_pct=0.35, trades=10, wins=9, losses=1, net_pnl=12.0, total_cost=90.0
        ),
        _make_metrics(
            "S_SMALL_LOSS",
            base_pct=0.20,
            trades=8,
            wins=6,
            losses=2,
            net_pnl=-2.50,
            total_cost=70.0,
            drawdown_usdc=2.50,
        ),
    ]
    plan = evaluate_portfolio_risk(metrics, wallet_equity_usdc=100.0)
    d_small = plan.decisions["S_SMALL_LOSS"]
    assert d_small.tier == RiskTier.SMALL_LOSS
    assert d_small.bet_size_mode == BetSizeMode.MIN_FLOOR
    assert d_small.force_min_bet is True
    assert d_small.demoted_to_paper is False
    assert d_small.allocated_budget_pct == pytest.approx(0.06, abs=1e-4)

    # Remaining deployable budget (70% - 6% = 64%) flows to the two PROFIT strategies (<=35% each)
    assert plan.decisions["S_WIN1"].allocated_budget_pct + plan.decisions[
        "S_WIN2"
    ].allocated_budget_pct == pytest.approx(0.64, abs=1e-4)
    assert plan.idle_cash_pct == pytest.approx(0.30, abs=1e-4)

    # Verify sizing.py respects force_min_bet=True strictly
    params = StrategyParams(
        dynamic_sizing_enabled=True,
        dynamic_max_risk_pct=0.40,
        dynamic_ref_entry_price=0.85,
        dynamic_min_clip_shares=5.0,
        dynamic_max_clip_shares=25.0,
        dynamic_max_net_shares_cap=30.0,
        min_free_balance_usdc=1.0,
        dynamic_min_free_reserve_pct=0.10,
        strategy_type="pure_poly",
        pure_poly={"sl_enabled": False},
    )
    sz = compute_dynamic_sizing(
        equity_usdc=50.0,
        free_usdc=50.0,
        peak_equity_usdc=50.0,
        params=params,
        force_min_bet=True,
    )
    assert sz.pause_build is False
    assert sz.clip_shares == pytest.approx(5.0)
    assert sz.max_net_shares == pytest.approx(5.0)
    assert "risk_min_floor" in sz.reason


@pytest.mark.parametrize(
    "case_kwargs",
    [
        {"net_pnl": -16.0, "trades": 3, "wins": 0, "losses": 3, "total_cost": 30.0},  # hard loss
        {"net_pnl": -9.0, "trades": 6, "wins": 3, "losses": 3, "total_cost": 60.0},  # pool loss
        {
            "net_pnl": 2.0,
            "trades": 12,
            "wins": 7,
            "losses": 5,
            "total_cost": 120.0,
            "rolling_trades": 6,
            "rolling_pnl": -7.0,
            "rolling_cost": 55.0,
        },  # rolling ROI deterioration
        {
            "net_pnl": -3.0,
            "trades": 6,
            "wins": 2,
            "losses": 4,
            "total_cost": 50.0,
            "consecutive_losses": 4,
        },  # loss streak
    ],
)
def test_major_loss_demotes_to_paper_and_reclaims_budget(case_kwargs: dict[str, object]) -> None:
    """Major loss triggers DEMOTED_PAPER with 0% live pool and flows capital to PROFIT."""
    metrics = [
        _make_metrics(
            "S_PROFIT", base_pct=0.50, trades=15, wins=14, losses=1, net_pnl=20.0, total_cost=150.0
        ),
        _make_metrics("S_BLOWN", base_pct=0.30, **case_kwargs),  # type: ignore[arg-type]
    ]
    plan = evaluate_portfolio_risk(metrics, wallet_equity_usdc=100.0)
    blown = plan.decisions["S_BLOWN"]
    assert blown.tier == RiskTier.DEMOTED_PAPER
    assert blown.demoted_to_paper is True
    assert blown.allocated_budget_pct == 0.0
    assert blown.bet_size_mode == BetSizeMode.PAPER_ONLY

    # Single remaining PROFIT strategy is capped at max_strategy_pct=0.35; excess stays idle!
    assert plan.decisions["S_PROFIT"].allocated_budget_pct == pytest.approx(0.35)
    assert plan.idle_cash_pct == pytest.approx(0.65)


def test_never_forces_capital_into_losing_strategies_when_no_profit_exists() -> None:
    """When zero PROFIT strategies exist, idle cash stays unallocated rather than feeding losers."""
    metrics = [
        _make_metrics(
            "L1", base_pct=0.50, trades=6, wins=4, losses=2, net_pnl=-2.0, total_cost=50.0
        ),
        _make_metrics(
            "L2", base_pct=0.50, trades=6, wins=1, losses=5, net_pnl=-15.0, total_cost=50.0
        ),
    ]
    plan = evaluate_portfolio_risk(metrics, wallet_equity_usdc=100.0)
    assert plan.decisions["L1"].tier == RiskTier.SMALL_LOSS
    assert plan.decisions["L2"].tier == RiskTier.DEMOTED_PAPER
    assert plan.total_allocated_pct == pytest.approx(0.06, abs=1e-4)
    assert plan.idle_cash_pct == pytest.approx(0.94, abs=1e-4)


def test_pg_risk_persistence_rolling_metrics_and_probation_hysteresis(pg_dsn: str) -> None:
    """TradeStore persists risk states/events and evaluates epoch-scoped rolling metrics."""
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    try:
        # Record 5 losing live windows for S1
        for i in range(5):
            store.record_window_result(
                mode="LIVE",
                symbol="BTC",
                interval_mins=5,
                condition_id=f"0xwin{i}",
                winner="Down",
                resolution_source="test",
                side_traded="Up",
                spot_open=50000.0,
                spot_close=49900.0,
                up_shares=5.0,
                dn_shares=0.0,
                merged_shares=0.0,
                total_cost=4.25,
                total_fees=0.05,
                payout=0.0,
                net_pnl=-4.25,
                cumulative_pnl=-4.25 * (i + 1),
                maker_fills=0,
                taker_fills=1,
                flips=0,
                strategy_id="POLY-TEST-5M",
            )
    finally:
        store.close(wait_sec=2.0)

    m = TradeStore.build_strategy_performance_metrics(
        db_path,
        strategy_id="POLY-TEST-5M",
        label="Test-5m",
        base_weight_pct=0.25,
        rolling_window=10,
    )
    assert m.trades == 5
    assert m.losses == 5
    assert m.consecutive_losses == 5
    assert m.net_pnl == pytest.approx(-21.25)

    plan = evaluate_portfolio_risk([m], wallet_equity_usdc=100.0)
    dec = plan.decisions["POLY-TEST-5M"]
    assert dec.tier == RiskTier.DEMOTED_PAPER

    TradeStore.upsert_strategy_risk_state(
        db_path,
        PersistedRiskState(
            strategy_id=dec.strategy_id,
            tier=dec.tier,
            allocated_budget_pct=dec.allocated_budget_pct,
            bet_size_mode=dec.bet_size_mode,
            risk_scale=dec.risk_scale,
            reason=dec.reason,
            updated_at_utc=plan.evaluated_at_utc,
            demoted_at_utc=dec.demoted_at_utc,
            evaluation_epoch_utc=dec.evaluation_epoch_utc,
            manual_override=dec.manual_override,
        ),
    )
    TradeStore.record_risk_tier_event(
        db_path,
        strategy_id=dec.strategy_id,
        prev_tier="PROFIT",
        new_tier=dec.tier.value,
        allocated_budget_pct=0.0,
        bet_size_mode=dec.bet_size_mode.value,
        reason=dec.reason,
        wallet_equity_usdc=100.0,
        net_pnl=m.net_pnl,
        trades=m.trades,
    )

    loaded = TradeStore.query_strategy_risk_states(db_path)
    assert loaded["POLY-TEST-5M"].tier == RiskTier.DEMOTED_PAPER
    events = TradeStore.query_recent_risk_events(db_path, limit=5)
    assert len(events) == 1
    assert events[0]["new_tier"] == "DEMOTED_PAPER"

    # Sticky demotion unless auto_promote enabled and paper recovery met
    sticky_plan = evaluate_portfolio_risk([m], previous_states=loaded, wallet_equity_usdc=100.0)
    assert sticky_plan.decisions["POLY-TEST-5M"].tier == RiskTier.DEMOTED_PAPER

    # Manual probation hysteresis: stays SMALL_LOSS until probation_min_trades fresh trades
    prob_state = {
        "POLY-TEST-5M": PersistedRiskState(
            strategy_id="POLY-TEST-5M",
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=0.06,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason="manual_promote",
            updated_at_utc="2099-01-01T00:00:00+00:00",
            evaluation_epoch_utc="2099-01-01T00:00:00+00:00",
            manual_override="PROBATION",
        )
    }
    fresh_m = _make_metrics(
        "POLY-TEST-5M", base_pct=0.20, trades=1, wins=1, losses=0, net_pnl=1.0, total_cost=5.0
    )
    prob_plan = evaluate_portfolio_risk(
        [fresh_m], previous_states=prob_state, wallet_equity_usdc=100.0
    )
    assert prob_plan.decisions["POLY-TEST-5M"].tier == RiskTier.SMALL_LOSS
    assert prob_plan.decisions["POLY-TEST-5M"].force_min_bet is True

    # Once >= 3 fresh profitable trades complete, graduates back to PROFIT!
    grad_m = _make_metrics(
        "POLY-TEST-5M", base_pct=0.20, trades=3, wins=3, losses=0, net_pnl=3.0, total_cost=15.0
    )
    grad_plan = evaluate_portfolio_risk(
        [grad_m], previous_states=prob_state, wallet_equity_usdc=100.0
    )
    assert grad_plan.decisions["POLY-TEST-5M"].tier == RiskTier.PROFIT


def test_strategy_hot_demotion_blocks_live_orders_and_simulates_paper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot-demoted strategy never calls submit_order and simulates paper fills/settlements."""
    params = StrategyParams(
        symbol="BTC",
        interval_mins=5,
        strategy_type="pure_poly",
        min_order_shares=5.0,
    )
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        allocated_budget_pct=0.20,
        strategy_id=StrategyId("POLY-HOT-DEMOTE"),
    )
    strat = BuyOnlyFavoriteMMStrategy(cfg, use_binance_feed=False)

    live_submits: list[object] = []
    monkeypatch.setattr(strat, "submit_order", lambda o: live_submits.append(o))

    # Build a flat window context
    sm = strat._create_state_machine(
        condition_id="0xhot1",
        window_start_ns=0,
        window_end_ns=300_000_000_000,
    )
    ctx = _WindowContext(
        condition_id="0xhot1",
        up_instrument_id=SimpleNamespace(value="UP.POLY"),  # type: ignore[arg-type]
        down_instrument_id=SimpleNamespace(value="DN.POLY"),  # type: ignore[arg-type]
        sm=sm,
        book_up=BookTop(bid=0.87, ask=0.89),
        book_dn=BookTop(bid=0.10, ask=0.12),
    )
    strat._windows["0xhot1"] = ctx

    # Apply DEMOTED_PAPER directive
    strat.apply_risk_directive(
        tier=RiskTier.DEMOTED_PAPER.value,
        allocated_budget_pct=0.0,
        risk_scale=0.0,
        force_min_bet=True,
        demoted_to_paper=True,
        reason="major_loss_test",
    )
    assert strat.is_demoted_to_paper is True
    assert strat.effective_allocated_budget_pct() == 0.0

    # Executing BUILD actions must NOT touch live submit_order; must go to local paper sim
    strat._execute_actions(
        ctx,
        [PlaceTakerBuy(outcome="Up", max_price=0.90, shares=5.0, intent=OrderIntent.BUILD)],
        100_000_000_000,
    )
    assert live_submits == []
    assert len(strat._demoted_shadow_orders) == 1

    # At +300ms (< 400ms realistic taker sim latency) -> must still be in-flight
    strat._step_demoted_paper_orders(100_300_000_000)
    assert ctx.sm.up_shares == pytest.approx(0.0)

    # Advance clock past 400ms taker sim latency -> simulated paper fill!
    strat._step_demoted_paper_orders(100_450_000_000)
    assert ctx.sm.up_shares == pytest.approx(5.0)
    # Paper inventory MUST NOT reduce live locked_collateral_usdc
    assert strat.locked_collateral_usdc() == 0.0

    # Settle paper window -> updates demoted paper counters, NEVER touches live PnL
    ctx.resolved_winner = "Up"
    strat._settle_window(ctx, 305_000_000_000)
    assert strat._live_wins == 0
    assert strat._live_cumulative_pnl == 0.0
    assert strat._demoted_paper_wins == 1
    assert strat._demoted_paper_pnl > 0.0

    # Maker bid also routes purely to demoted paper without live submit
    strat._execute_actions(
        ctx,
        [PlaceMakerBid(outcome="Up", price=0.88, size=5.0, intent=OrderIntent.BUILD)],
        101_000_000_000,
    )
    assert live_submits == []


def test_service_startup_boots_persisted_demoted_slot_as_shadow_paper(
    pg_dsn: str,
) -> None:
    """Persisted DEMOTED_PAPER live slot boots directly as ShadowPaper on restart."""
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
    from poly_mm.service import ServiceManifest, StrategySlotSpec, build_multi_strategy_runtime

    dsn = pg_dsn
    TradeStore.upsert_strategy_risk_state(
        dsn,
        PersistedRiskState(
            strategy_id="POLY-PURE-BTC5M-L1",
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason="persisted_major_loss",
            updated_at_utc="2026-12-07T00:00:00+00:00",
            demoted_at_utc="2026-12-07T00:00:00+00:00",
        ),
    )

    manifest = ServiceManifest(
        service_name="test-risk-svc",
        mode="live",
        pg_dsn=dsn,
        portfolio_risk=PortfolioRiskConfig(enabled=True),
        strategies=[
            StrategySlotSpec(
                id="POLY-PURE-BTC15M",
                label="Pure-15m",
                config="config/research/btc_15m_pure_poly_live.json",
                mode="live",
                allocated_budget_pct=0.60,
            ),
            StrategySlotSpec(
                id="POLY-PURE-BTC5M-L1",
                label="Pure-5m",
                config="config/research/btc_5m_pure_taker_canary.json",
                mode="live",
                allocated_budget_pct=0.40,
            ),
        ],
    )
    rt = build_multi_strategy_runtime(manifest, dry_run=True, pg_dsn=dsn)
    try:
        slot_by_id = {str(s.strategy_id): s for s in rt.slots}
        assert not isinstance(slot_by_id["POLY-PURE-BTC15M"].strategy, ShadowPaperBuyOnlyMMStrategy)
        assert isinstance(slot_by_id["POLY-PURE-BTC5M-L1"].strategy, ShadowPaperBuyOnlyMMStrategy)
        assert slot_by_id["POLY-PURE-BTC5M-L1"].demoted_from_live is True
        assert slot_by_id["POLY-PURE-BTC5M-L1"].mode == "paper"
        # Hard guard: demoted ShadowPaper strategy physically cannot submit live orders
        with pytest.raises(RuntimeError, match="must NEVER submit orders"):
            slot_by_id["POLY-PURE-BTC5M-L1"].strategy.submit_order(None)
    finally:
        rt.close()


def test_live_manifest_loads_with_permanent_portfolio_risk_and_pure_5m_l0() -> None:
    """Production manifest has permanent portfolio_risk enabled and Pure-5m tightened to L0."""
    manifest = load_service_manifest("config/research/live_service_btc_hybrid_1h_har.json")
    assert manifest.portfolio_risk.enabled is True
    assert manifest.portfolio_risk.cash_reserve_pct == pytest.approx(0.30)
    assert manifest.portfolio_risk.upgrades_only_at_daily_maintenance is True
    assert manifest.portfolio_risk.allow_intraday_small_loss_recovery is False
    assert manifest.portfolio_risk.min_trades_for_eval == 20
    assert manifest.portfolio_risk.auto_promote_from_paper is True
    assert manifest.portfolio_risk.max_strategy_pct == pytest.approx(0.25)
    assert manifest.portfolio_risk.small_loss_min_pct == pytest.approx(0.06)
    assert manifest.portfolio_risk.major_loss_pool_pct == pytest.approx(0.32)
    assert manifest.portfolio_risk.eliminate_pool_roi_pct == pytest.approx(-1.0)
    assert len(manifest.strategies) == 27
    live_slots = [s for s in manifest.strategies if (s.mode or manifest.mode) == "live"]
    paper_slots = [s for s in manifest.strategies if (s.mode or manifest.mode) == "paper"]
    assert len(live_slots) == 6
    assert len(paper_slots) == 21
    assert all(s.risk_group == "low_risk" for s in live_slots)
    assert sum(1 for s in paper_slots if s.risk_group == "medium_risk") == 6
    assert sum(1 for s in paper_slots if s.risk_group == "low_risk") == 15

    # Verify TG cards render cleanly
    m = _make_metrics(
        "POLY-PURE-BTC15M", label="Pure-15m-FLB", base_pct=0.38, net_pnl=15.0, total_cost=200.0
    )
    plan = evaluate_portfolio_risk([m], wallet_equity_usdc=96.8)
    card = format_risk_allocation_card(
        time_bj="12-07 18:40:00",
        wallet_equity_usdc=96.8,
        decisions=list(plan.decisions.values()),
        total_allocated_pct=plan.total_allocated_pct,
        idle_cash_pct=plan.idle_cash_pct,
    )
    assert "实盘动态风控分池" in card
    assert "Pure-15m-FLB" in card

    alert = format_risk_tier_change_alert(
        time_bj="12-07 18:40:00",
        decision=plan.decisions["POLY-PURE-BTC15M"],
        wallet_equity_usdc=96.8,
    )
    assert "Pure-15m-FLB" in alert


def test_dd_stop_circuit_breaker_auto_demotes_to_paper_and_keeps_trading(
    pg_dsn: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When live DD stop trips (e.g. Pure-5m-L0 43.9% >= 35%), auto-demote to Shadow Paper,
    persist DEMOTED_PAPER to SQLite, trigger rebalance callback, and keep trading in paper mode."""
    from typing import Any

    from nautilus_trader.model import InstrumentId

    from poly_mm.config import load_params
    from poly_mm.sizing import compute_dynamic_sizing
    from poly_mm.strategies.pure_poly import PurePolyStrategy

    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    rebalance_calls: list[tuple[str, str]] = []
    tg_alerts: list[tuple[str, str]] = []
    submitted_live: list[Any] = []

    try:
        params = load_params("config/research/btc_5m_pure_taker_canary.json")
        assert params.demote_to_paper_on_circuit_breaker is True
        cfg = BuyOnlyMMConfig(
            spot_instrument_id=None,  # type: ignore[arg-type]
            params=params,
            store=store,
            allocated_budget_pct=0.11,
            strategy_label="Pure-5m-L0",
            on_circuit_breaker_demote_fn=lambda sid, reason: rebalance_calls.append((sid, reason)),
            strategy_id=StrategyId("POLY-PURE-BTC5M-L1"),
        )
        strat = PurePolyStrategy(cfg)
        monkeypatch.setattr(strat, "_is_live_strategy", lambda: True)
        monkeypatch.setattr(strat, "submit_order", submitted_live.append)
        monkeypatch.setattr(strat, "_total_wallet_equity_usdc", lambda: 96.8)
        monkeypatch.setattr(
            strat,
            "_tg_send_throttled",
            lambda key, text, min_interval_sec=0.0: tg_alerts.append((key, text)),
        )

        # Reproduce exact live incident: equity $5.44 / HWM $9.70 -> DD 43.9% >= 35%
        dec = compute_dynamic_sizing(
            equity_usdc=5.44, free_usdc=5.44, peak_equity_usdc=9.70, params=params
        )
        assert dec.pause_build is True
        assert dec.reason == "dd_stop"

        w_start = 1_760_000_000 * 1_000_000_000
        w_end = w_start + 300 * 1_000_000_000
        sm = strat._create_state_machine(
            condition_id="0xCBDD1", window_start_ns=w_start, window_end_ns=w_end
        )
        sm.set_unfrozen_sizing(dec)
        ctx = _WindowContext(
            condition_id="0xCBDD1",
            up_instrument_id=InstrumentId.from_str("UP.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("DN.POLYMARKET"),
            sm=sm,
        )
        ctx.book_up = BookTop(bid=0.89, ask=0.90)
        ctx.book_dn = BookTop(bid=0.09, ask=0.10)
        strat._windows["0xCBDD1"] = ctx

        t0 = w_start + 120 * 1_000_000_000
        strat._execute_actions(
            ctx,
            [PlaceTakerBuy(outcome="Up", shares=5.0, max_price=0.92, intent=OrderIntent.BUILD)],
            t0,
        )

        # 1. Zero live orders submitted, strategy hot-demoted to DEMOTED_PAPER
        assert submitted_live == []
        assert strat.is_demoted_to_paper is True
        assert strat._risk_tier == "DEMOTED_PAPER"
        assert strat._dynamic_budget_pct_override == 0.0

        # 2. Strategy did NOT stop: immediately placed a simulated shadow paper order!
        assert "0xCBDD1" in strat._demoted_window_cids
        assert len(strat._demoted_shadow_orders) == 1
        shadow_cid = next(iter(strat._demoted_shadow_orders))
        assert shadow_cid.startswith("DEMP-POLY-PURE-BTC5M-L1-")

        # 3. Persisted to SQLite (survives restarts) + audit event logged + rebalance callback fired
        persisted = TradeStore.query_strategy_risk_states(db_path)
        assert "POLY-PURE-BTC5M-L1" in persisted
        assert persisted["POLY-PURE-BTC5M-L1"].tier == RiskTier.DEMOTED_PAPER
        assert "circuit_breaker_dd_stop" in persisted["POLY-PURE-BTC5M-L1"].reason

        events = TradeStore.query_recent_risk_events(db_path, limit=5)
        assert len(events) == 1
        assert events[0]["strategy_id"] == "POLY-PURE-BTC5M-L1"
        assert events[0]["new_tier"] == "DEMOTED_PAPER"

        assert len(rebalance_calls) == 1
        assert rebalance_calls[0][0] == "POLY-PURE-BTC5M-L1"

        # 4. TG alert explicitly reports Shadow Paper demotion instead of strategy pause
        assert any("circuit_breaker_dd_stop" in k for k, _ in tg_alerts)
        assert any("已自动降级为同进程模拟纸盘继续运行" in txt for _, txt in tg_alerts)

        # 5. Next window sizing refresh does NOT pause the demoted paper strategy!
        sm2 = strat._create_state_machine(
            condition_id="0xCBDD2",
            window_start_ns=w_end,
            window_end_ns=w_end + 300 * 1_000_000_000,
        )
        ctx2 = _WindowContext(
            condition_id="0xCBDD2",
            up_instrument_id=InstrumentId.from_str("UP2.POLYMARKET"),
            down_instrument_id=InstrumentId.from_str("DN2.POLYMARKET"),
            sm=sm2,
        )
        strat._windows["0xCBDD2"] = ctx2
        assert strat._refresh_window_sizing(ctx2, w_end + 60 * 1_000_000_000) is None
        assert ctx2.sm.sizing_decision is None
    finally:
        store.close()


def test_apply_risk_directive_scales_hwm_on_pool_resize() -> None:
    """Shrinking pool % (e.g. PROFIT 10% -> SMALL_LOSS 6%) scales HWM proportionally
    so allocation cuts never create fake DD circuit-breaker trips."""
    from poly_mm.config import load_params
    from poly_mm.strategies.pure_poly import PurePolyStrategy

    params = load_params("config/research/btc_5m_pure_taker_canary.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=None,  # type: ignore[arg-type]
        params=params,
        allocated_budget_pct=0.10,
        strategy_id=StrategyId("POLY-HWM-SCALE"),
    )
    strat = PurePolyStrategy(cfg)
    strat._bankroll_tracker.peak_equity_usdc = 10.0
    strat._bankroll_tracker._last_flat_equity = 9.5

    strat.apply_risk_directive(
        tier=RiskTier.SMALL_LOSS.value,
        allocated_budget_pct=0.06,
        risk_scale=0.5,
        force_min_bet=True,
        demoted_to_paper=False,
        reason="drawdown_caution",
    )
    assert strat._bankroll_tracker.peak_equity_usdc == pytest.approx(6.0, rel=1e-4)
    assert strat._bankroll_tracker._last_flat_equity == pytest.approx(5.7, rel=1e-4)


def test_intraday_downgrade_only_and_daily_0600_upgrade_ratchet() -> None:
    """Intraday rebalance allows immediate downgrades/cuts only; upgrades unlock at 06:00."""
    cfg = PortfolioRiskConfig(
        cash_reserve_pct=0.30,
        upgrades_only_at_daily_maintenance=True,
        auto_promote_from_paper=True,
        recovery_min_paper_trades=10,
        recovery_min_paper_roi=0.03,
        max_strategy_pct=0.35,
    )
    prev_states = {
        "S_PROFIT_HOLD": PersistedRiskState(
            strategy_id="S_PROFIT_HOLD",
            tier=RiskTier.PROFIT,
            allocated_budget_pct=0.26,
            bet_size_mode=BetSizeMode.PERCENTAGE,
            risk_scale=1.0,
            reason="profit_ok",
            updated_at_utc="2026-12-07T00:00:00+00:00",
        ),
        "S_DOWNGRADE": PersistedRiskState(
            strategy_id="S_DOWNGRADE",
            tier=RiskTier.PROFIT,
            allocated_budget_pct=0.18,
            bet_size_mode=BetSizeMode.PERCENTAGE,
            risk_scale=1.0,
            reason="profit_ok",
            updated_at_utc="2026-12-07T00:00:00+00:00",
        ),
        "S_SMALL_RECOVERED": PersistedRiskState(
            strategy_id="S_SMALL_RECOVERED",
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=0.06,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason="small_loss_earlier",
            updated_at_utc="2026-12-07T00:00:00+00:00",
        ),
        "S_PAPER_RECOVERED": PersistedRiskState(
            strategy_id="S_PAPER_RECOVERED",
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason="major_loss_earlier",
            updated_at_utc="2026-12-07T00:00:00+00:00",
            demoted_at_utc="2026-12-07T00:00:00+00:00",
        ),
    }
    metrics = [
        _make_metrics(
            "S_PROFIT_HOLD",
            base_pct=0.26,
            trades=20,
            wins=18,
            losses=2,
            net_pnl=18.0,
            total_cost=200.0,
        ),
        # Suffers major loss -> must downgrade IMMEDIATELY intraday
        _make_metrics(
            "S_DOWNGRADE",
            base_pct=0.18,
            trades=6,
            wins=1,
            losses=5,
            net_pnl=-16.0,
            total_cost=60.0,
            consecutive_losses=4,
        ),
        # Recovered to profitable -> must NOT upgrade intraday, ONLY at 06:00
        _make_metrics(
            "S_SMALL_RECOVERED",
            base_pct=0.12,
            trades=10,
            wins=9,
            losses=1,
            net_pnl=6.0,
            total_cost=60.0,
        ),
        # Qualified paper recovery (12W/0L, +10% ROI) -> must NOT upgrade intraday, ONLY at 06:00
        _make_metrics(
            "S_PAPER_RECOVERED",
            base_pct=0.08,
            trades=6,
            wins=2,
            losses=4,
            net_pnl=-6.0,
            total_cost=50.0,
            paper_trades=12,
            paper_wins=12,
            paper_losses=0,
            paper_pnl=6.0,
            paper_cost=60.0,
        ),
    ]

    # 1) Intraday evaluation (allow_upgrades=False):
    intraday = evaluate_portfolio_risk(
        metrics,
        previous_states=prev_states,
        wallet_equity_usdc=100.0,
        config=cfg,
        allow_upgrades=False,
    )
    # Downgrade executes IMMEDIATELY
    assert intraday.decisions["S_DOWNGRADE"].tier == RiskTier.DEMOTED_PAPER
    assert intraday.decisions["S_DOWNGRADE"].allocated_budget_pct == 0.0
    # Upgrades are BLOCKED intraday
    assert intraday.decisions["S_SMALL_RECOVERED"].tier == RiskTier.SMALL_LOSS
    assert "[upgrade_at_06:00]" in intraday.decisions["S_SMALL_RECOVERED"].reason
    assert intraday.decisions["S_PAPER_RECOVERED"].tier == RiskTier.DEMOTED_PAPER
    assert "[upgrade_at_06:00]" in intraday.decisions["S_PAPER_RECOVERED"].reason
    # Profit sibling does NOT expand above previous 26% intraday; freed capital goes to cash reserve
    assert intraday.decisions["S_PROFIT_HOLD"].allocated_budget_pct == pytest.approx(0.26)
    assert intraday.idle_cash_pct >= 0.68 - 1e-4

    # 2) Daily 06:00 maintenance evaluation (allow_upgrades=True):
    daily = evaluate_portfolio_risk(
        metrics,
        previous_states=prev_states,
        wallet_equity_usdc=100.0,
        config=cfg,
        allow_upgrades=True,
    )
    assert daily.decisions["S_DOWNGRADE"].tier == RiskTier.DEMOTED_PAPER
    assert daily.decisions["S_SMALL_RECOVERED"].tier == RiskTier.PROFIT
    assert daily.decisions["S_PAPER_RECOVERED"].tier == RiskTier.SMALL_LOSS
    assert daily.decisions["S_PAPER_RECOVERED"].manual_override == "PROBATION"
    # Pool expansion unlocked at 06:00 while strictly preserving >= 30% cash reserve
    assert daily.decisions["S_PROFIT_HOLD"].allocated_budget_pct > 0.26
    assert daily.decisions["S_PROFIT_HOLD"].allocated_budget_pct <= 0.35 + 1e-6
    assert daily.total_allocated_pct <= 0.70 + 1e-6
    assert daily.idle_cash_pct >= 0.30 - 1e-6


def test_sl_aware_small_loss_and_warmup_floor_prevents_cash_deadlock() -> None:
    """SL-enabled strategies in SMALL_LOSS/WARMUP must receive enough cash for 5sh + SL hedge."""
    from poly_mm.config import load_params
    from poly_mm.service import _slot_min_operable_floor_usdc

    repo_root = Path(__file__).resolve().parent.parent
    almach_params = load_params(repo_root / "config/research/btc_5m_almach_live.json")
    floor_usdc = _slot_min_operable_floor_usdc(almach_params)
    assert floor_usdc == pytest.approx(7.30)

    # Non-SL strategies must keep floor=0.0 so existing SMALL_LOSS caps stay unchanged
    pure15_params = load_params(repo_root / "config/research/btc_15m_pure_poly_live.json")
    assert _slot_min_operable_floor_usdc(pure15_params) == 0.0

    cfg = PortfolioRiskConfig(
        warmup_max_pct=0.08,
        small_loss_min_pct=0.06,
        small_loss_max_pct=0.08,
        min_order_floor_usdc=5.25,
    )
    metrics = [
        StrategyPerformanceMetrics(
            strategy_id="POLY-ALMACH-BTC5M",
            label="Almach-5m-Opt",
            base_weight_pct=0.10,
            trades=2,
            wins=1,
            losses=1,
            net_pnl=-3.74,
            total_cost=12.0,
            rolling_trades=2,
            rolling_wins=1,
            rolling_losses=1,
            rolling_pnl=-3.74,
            rolling_cost=12.0,
            min_operable_floor_usdc=floor_usdc,
        ),
        StrategyPerformanceMetrics(
            strategy_id="POLY-NONSL-SMALL",
            label="NonSL",
            base_weight_pct=0.22,
            trades=5,
            wins=3,
            losses=2,
            net_pnl=-2.0,
            total_cost=40.0,
            rolling_trades=5,
            rolling_wins=3,
            rolling_losses=2,
            rolling_pnl=-2.0,
            rolling_cost=40.0,
            min_operable_floor_usdc=0.0,
        ),
        StrategyPerformanceMetrics(
            strategy_id="POLY-ALMACH-WARMUP",
            label="Almach-Warmup",
            base_weight_pct=0.10,
            trades=0,
            min_operable_floor_usdc=floor_usdc,
        ),
    ]
    plan = evaluate_portfolio_risk(metrics, wallet_equity_usdc=85.0, config=cfg)

    # SL-enabled SMALL_LOSS gets ~$7.30 (~8.59%), clearing sizing.py's hedge threshold
    almach_dec = plan.decisions["POLY-ALMACH-BTC5M"]
    assert almach_dec.tier == RiskTier.SMALL_LOSS
    assert almach_dec.allocated_budget_usdc is not None
    assert almach_dec.allocated_budget_usdc >= 7.29
    sz = compute_dynamic_sizing(
        equity_usdc=almach_dec.allocated_budget_usdc,
        free_usdc=almach_dec.allocated_budget_usdc,
        peak_equity_usdc=almach_dec.allocated_budget_usdc,
        params=almach_params,
        force_min_bet=True,
    )
    assert sz.pause_build is False
    assert sz.clip_shares == pytest.approx(5.0)

    # Non-SL SMALL_LOSS stays strictly capped at small_loss_max_pct (<= 8%)
    nonsl_dec = plan.decisions["POLY-NONSL-SMALL"]
    assert nonsl_dec.tier == RiskTier.SMALL_LOSS
    assert nonsl_dec.allocated_budget_pct <= 0.08 + 1e-6

    # SL-enabled WARMUP also rises above warmup_max_pct=0.08 up to needed floor (<= base 0.10)
    warmup_dec = plan.decisions["POLY-ALMACH-WARMUP"]
    assert warmup_dec.tier == RiskTier.WARMUP
    assert warmup_dec.allocated_budget_usdc is not None
    assert warmup_dec.allocated_budget_usdc >= 7.29


def test_negative_100pct_roi_permanently_eliminates_without_paper_retention() -> None:
    """Strategies hitting <= -100% pool ROI are permanently ELIMINATED with NO paper slot."""
    cfg = PortfolioRiskConfig(eliminate_pool_roi_pct=-1.0, eliminate_trade_roi_pct=-1.0)
    # 1) Small 3-trade cold streak (-$13.50 on $36 pool = -37.5%) -> MAJOR_LOSS, NOT eliminated
    m_cold = _make_metrics(
        "S_COLD",
        base_pct=0.24,
        trades=3,
        wins=0,
        losses=3,
        net_pnl=-13.50,
        total_cost=13.50,
        consecutive_losses=3,
    )
    # 2) Full pool wipeout (-$15.50 on $15 pool = -103.3% <= -100%) -> ELIMINATED permanently
    m_wiped = _make_metrics(
        "S_WIPED",
        base_pct=0.10,
        trades=5,
        wins=1,
        losses=4,
        net_pnl=-15.50,
        total_cost=22.0,
        consecutive_losses=4,
        paper_trades=15,
        paper_wins=15,
        paper_losses=0,
        paper_pnl=10.0,
        paper_cost=50.0,
    )
    plan = evaluate_portfolio_risk(
        [m_cold, m_wiped],
        wallet_equity_usdc=150.0,
        config=cfg,
        allow_upgrades=True,
    )
    assert plan.decisions["S_COLD"].tier == RiskTier.DEMOTED_PAPER
    dec_wiped = plan.decisions["S_WIPED"]
    assert dec_wiped.tier == RiskTier.ELIMINATED
    assert dec_wiped.bet_size_mode == BetSizeMode.ELIMINATED
    assert dec_wiped.allocated_budget_pct == 0.0
    assert dec_wiped.demoted_to_paper is False
    assert "eliminated_pool_wipeout" in dec_wiped.reason

    # 3) Sticky permanence: even with allow_upgrades=True & strong metrics, stays ELIMINATED
    prev = {
        "S_WIPED": PersistedRiskState(
            strategy_id="S_WIPED",
            tier=RiskTier.ELIMINATED,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.ELIMINATED,
            risk_scale=0.0,
            reason=dec_wiped.reason,
            updated_at_utc=plan.evaluated_at_utc,
            demoted_at_utc=dec_wiped.demoted_at_utc,
            evaluation_epoch_utc=dec_wiped.evaluation_epoch_utc,
        )
    }
    plan2 = evaluate_portfolio_risk(
        [
            _make_metrics(
                "S_WIPED",
                base_pct=0.10,
                trades=10,
                wins=10,
                losses=0,
                net_pnl=20.0,
                total_cost=50.0,
            )
        ],
        previous_states=prev,
        wallet_equity_usdc=150.0,
        config=cfg,
        allow_upgrades=True,
    )
    assert plan2.decisions["S_WIPED"].tier == RiskTier.ELIMINATED
    assert plan2.decisions["S_WIPED"].demoted_to_paper is False


def _warmup(sid: str, base_pct: float) -> StrategyPerformanceMetrics:
    return _make_metrics(
        sid,
        base_pct=base_pct,
        trades=0,
        wins=0,
        losses=0,
        net_pnl=0.0,
        total_cost=0.0,
    )


def _state(
    sid: str,
    *,
    tier: RiskTier = RiskTier.WARMUP,
    allocated: float = 0.10,
    pin: float | None = None,
    control_only: bool = False,
    manual_override: str | None = None,
) -> PersistedRiskState:
    return PersistedRiskState(
        strategy_id=sid,
        tier=tier,
        allocated_budget_pct=allocated,
        bet_size_mode=BetSizeMode.PERCENTAGE,
        risk_scale=1.0,
        reason="prev",
        updated_at_utc="2026-12-09T00:00:00+00:00",
        manual_override=manual_override,
        control_only=control_only,
        operator_quota_pct=pin,
    )


def test_operator_quota_overrides_intraday_ratchet_and_shrinks_unpinned() -> None:
    cfg = PortfolioRiskConfig(
        upgrades_only_at_daily_maintenance=True,
        max_strategy_pct=0.60,
        warmup_max_pct=0.40,
        cash_reserve_pct=0.30,
    )
    plan = evaluate_portfolio_risk(
        [_warmup("A", 0.10), _warmup("B", 0.10)],
        previous_states={"A": _state("A", allocated=0.10, pin=0.20)},
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    decision_a = plan.decisions["A"]
    assert decision_a.tier == RiskTier.WARMUP
    assert decision_a.allocated_budget_pct == 0.20
    assert decision_a.operator_quota_pct == 0.20
    assert plan.total_allocated_pct <= 0.70 + 1e-9

    crowded = evaluate_portfolio_risk(
        [_warmup("A", 0.10), _warmup("B", 0.40)],
        previous_states={"A": _state("A", allocated=0.10, pin=0.50)},
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert crowded.decisions["A"].allocated_budget_pct == 0.50
    assert crowded.decisions["A"].operator_quota_pct == 0.50
    assert crowded.decisions["B"].allocated_budget_pct == 0.20
    assert crowded.decisions["B"].operator_quota_pct is None
    assert abs(crowded.total_allocated_pct - 0.70) < 1e-6

    both = evaluate_portfolio_risk(
        [_warmup("A", 0.10), _warmup("B", 0.10)],
        previous_states={
            "A": _state("A", pin=0.50),
            "B": _state("B", pin=0.40),
        },
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert abs(
        both.decisions["A"].allocated_budget_pct + both.decisions["B"].allocated_budget_pct
        - 0.70
    ) < 1e-4
    assert both.decisions["A"].operator_quota_pct == 0.50
    assert both.decisions["B"].operator_quota_pct == 0.40
    assert both.decisions["A"].allocated_budget_pct < 0.50

    demoted = evaluate_portfolio_risk(
        [_warmup("A", 0.10)],
        previous_states={
            "A": _state("A", tier=RiskTier.DEMOTED_PAPER, allocated=0.0, pin=0.20),
        },
        wallet_equity_usdc=1000.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert demoted.decisions["A"].tier == RiskTier.DEMOTED_PAPER
    assert demoted.decisions["A"].allocated_budget_pct == 0.0
    assert demoted.decisions["A"].operator_quota_pct is None


def test_control_only_quota_does_not_freeze_warmup_tier() -> None:
    metrics = _make_metrics(
        "POLY-HAR-BTC60M",
        base_pct=0.18,
        trades=30,
        wins=20,
        losses=10,
        net_pnl=20.0,
        total_cost=40.0,
    )
    plan = evaluate_portfolio_risk(
        [metrics],
        previous_states={
            "POLY-HAR-BTC60M": _state(
                "POLY-HAR-BTC60M",
                allocated=0.0,
                pin=0.20,
                control_only=True,
            )
        },
        wallet_equity_usdc=1000.0,
        config=PortfolioRiskConfig(
            upgrades_only_at_daily_maintenance=True,
            max_strategy_pct=0.25,
        ),
        allow_upgrades=False,
    )
    decision = plan.decisions["POLY-HAR-BTC60M"]
    assert decision.tier == RiskTier.PROFIT
    assert decision.allocated_budget_pct == 0.20
    assert decision.operator_quota_pct == 0.20


def test_dust_partial_fill_does_not_inflate_loss_streak(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduces 2026-12-13 RGMM5M 0.16sh ($0.106) dust fill: keeps PnL, skips streak."""
    from poly_mm.api.queries import _compute_metrics_from_windows
    from poly_mm.api.schemas import WindowResultRow

    # 3 real losses with a $0.106 dust partial-fill loss in between (plus an earlier win)
    sample_rows = [
        ("2026-12-12T22:25:00+00:00", 3.36, +1.80),
        ("2026-12-12T22:50:00+00:00", 2.46, -2.46),
        ("2026-12-12T23:20:00+00:00", 3.11, -3.11),
        ("2026-12-12T23:25:00+00:00", 0.106, -0.106),  # 0.16sh dust partial fill
        ("2026-12-12T23:30:00+00:00", 2.92, -2.92),
    ]
    monkeypatch.setattr(
        TradeStore,
        "query_strategy_window_history",
        staticmethod(lambda *_a, **_kw: list(sample_rows)),
    )

    m_store = TradeStore.build_strategy_performance_metrics(
        "postgresql://unused",
        strategy_id="POLY-LIVE-RGMM5M",
        label="Regime-MM-5m",
        base_weight_pct=0.12,
        rolling_window=10,
        dust_streak_min_cost_usdc=0.50,
    )
    assert m_store.trades == 5
    assert m_store.consecutive_losses == 3
    assert m_store.total_cost == pytest.approx(sum(c for _, c, _ in sample_rows))
    assert m_store.net_pnl == pytest.approx(sum(p for _, _, p in sample_rows))

    # Same sequence via API metrics builder must match identically, and a tiny dust win
    # must NOT reset an existing 3L streak.
    api_rows = [
        WindowResultRow(
            id=i + 1,
            settled_at_utc=ts,
            settled_at_bj=ts,
            mode="LIVE",
            strategy_id="POLY-LIVE-RGMM5M",
            symbol="BTC",
            interval_mins=5,
            condition_id=f"0xc{i}",
            winner="Up",
            resolution_source="onchain_instrument_close",
            side_traded="Down",
            up_shares=0.0,
            dn_shares=5.0 if cost >= 0.5 else 0.16,
            merged_shares=0.0,
            total_cost=cost,
            total_fees=0.0,
            payout=max(0.0, cost + pnl),
            net_pnl=pnl,
            cumulative_pnl=0.0,
            maker_fills=0,
            taker_fills=1,
            flips=0,
        )
        for i, (ts, cost, pnl) in enumerate(
            [*sample_rows, ("2026-12-12T23:35:00+00:00", 0.10, +0.06)]
        )
    ]
    m_api = _compute_metrics_from_windows(
        api_rows,
        strategy_id="POLY-LIVE-RGMM5M",
        label="Regime-MM-5m",
        base_weight_pct=0.12,
        rolling_window=10,
        dust_streak_min_cost_usdc=0.50,
    )
    assert m_api.consecutive_losses == 3
    assert m_api.net_pnl == pytest.approx(sum(p for _, _, p in sample_rows) + 0.06)

    # With 3 real losses (below max_consecutive_losses=4) and positive lifetime PnL,
    # the allocator must NOT demote to DEMOTED_PAPER.
    m_positive = _make_metrics(
        "POLY-LIVE-RGMM5M",
        base_pct=0.12,
        trades=49,
        wins=28,
        losses=21,
        net_pnl=15.41,
        total_cost=128.44,
        rolling_trades=10,
        rolling_pnl=-9.91,
        rolling_cost=26.0,
        consecutive_losses=m_store.consecutive_losses,
    )
    plan = evaluate_portfolio_risk(
        [m_positive],
        previous_states={"POLY-LIVE-RGMM5M": _state("POLY-LIVE-RGMM5M", tier=RiskTier.SMALL_LOSS)},
        wallet_equity_usdc=103.56,
        config=PortfolioRiskConfig(
            max_consecutive_losses=4,
            major_loss_rolling_usdc=10.0,
        ),
        allow_upgrades=False,
    )
    assert plan.decisions["POLY-LIVE-RGMM5M"].tier != RiskTier.DEMOTED_PAPER
