"""Tests for MarketIntelHub, P0/P1 medium-horizon upgrades, and new 4h HAR-MR live strategy."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from poly_mm.config import load_params
from poly_mm.har_mr_1h import (
    Btc1hHarMrParams,
    Btc1hHarMrStateMachine,
    Closed1mBar,
    HarMr1hTracker,
    eff_tau_min,
    effective_taker_ask,
    norm_cdf,
)
from poly_mm.intel import (
    MarketIntelConfig,
    MarketIntelHub,
    MarketIntelSnapshot,
    book_obi_net,
    odds_and_kelly_shares,
    student_t_cdf_df12,
)
from poly_mm.pure_mm import PurePolyParams, PurePolyStateMachine
from poly_mm.service import build_multi_strategy_runtime, load_service_manifest
from poly_mm.state_machine import BookTop, PlaceTakerBuy
from poly_mm.storage import TradeStore

REPO_ROOT = Path(__file__).resolve().parent.parent
NS_PER_SEC = 1_000_000_000
MS_PER_MIN = 60_000


def _seed_bars(
    tracker: HarMr1hTracker,
    ws_ms: int,
    *,
    count: int = 300,
    base_price: float = 50_000.0,
    osc_bps: float = 8.0,
) -> float:
    bars: list[Closed1mBar] = []
    px = base_price
    start = ws_ms - count * MS_PER_MIN
    for i in range(count):
        cur_osc = osc_bps if i >= count - 60 else osc_bps * 0.4
        step = (cur_osc if i % 2 == 0 else -cur_osc) * 1e-4
        nxt = px * math.exp(step)
        hi = max(px, nxt) * 1.0002
        lo = min(px, nxt) * 0.9998
        bars.append(Closed1mBar(start + i * MS_PER_MIN, px, hi, lo, nxt, 25.0, 13.0))
        px = nxt
    bars.append(Closed1mBar(ws_ms, px, px * 1.001, px * 0.999, px * 1.0004, 30.0, 16.0))
    tracker.seed_closed_1m_bars(bars, now_ns=(ws_ms + 120_000) * 1_000_000)
    return px


def test_student_t12_book_obi_and_odds_kelly_math() -> None:
    assert student_t_cdf_df12(0.0) == pytest.approx(0.5, abs=1e-12)
    assert student_t_cdf_df12(2.0) + student_t_cdf_df12(-2.0) == pytest.approx(1.0, abs=1e-12)
    # Student-t(12) has fatter tails than Gaussian -> lower P(Up) for z > 0
    assert student_t_cdf_df12(2.0) < norm_cdf(2.0)

    # Heavy ask wall on Up & heavy bid on Down -> negative OBI for Up
    b_up = BookTop(0.89, 0.90, bid_size=10.0, ask_size=190.0)
    b_dn = BookTop(0.10, 0.11, bid_size=180.0, ask_size=20.0)
    obi_up = book_obi_net(b_up, b_dn, "Up")
    assert obi_up is not None and obi_up < -0.75

    # Odds-aware notional cap shrinks 0.94 bets relative to 0.76 ref price, never below min_shares
    sh = odds_and_kelly_shares(
        base_shares=10.0,
        min_shares=5.0,
        actual_ask=0.94,
        ref_entry_price=0.76,
        ev=0.02,
        eff_ask=0.945,
        kelly_fraction=0.25,
        kelly_ref_risk_pct=0.15,
        odds_aware=True,
    )
    assert 5.0 <= sh <= 8.0


def test_har_1h_settlement_skip_rv60_floor_dvol_t12_and_vetoes() -> None:
    # 2026-12-07 23:00:00 UTC -> settles at 00:00 UTC (must be skipped by skip_settlement_utc_hours)
    ws_23z = 1_796_684_400
    sm_23 = Btc1hHarMrStateMachine(
        "0x23z",
        ws_23z * NS_PER_SEC,
        (ws_23z + 3600) * NS_PER_SEC,
        Btc1hHarMrParams(skip_utc_hours=(0, 8, 16), skip_settlement_utc_hours=(0, 8, 16)),
    )
    acts = sm_23.on_book_update(
        (ws_23z + 2000) * NS_PER_SEC, BookTop(0.85, 0.86, 50, 50), BookTop(0.14, 0.15, 50, 50)
    )
    assert acts == []
    assert sm_23.blocked_by_reason["skip_settlement_hour"] == 1

    # 11:00 UTC window: verify RV60 floor prevents UTC_HOUR_VOL_MULT[11]=0.73 from underestimating
    ws_11z = 1_796_641_200
    tracker = HarMr1hTracker()
    open_px = _seed_bars(tracker, ws_11z * 1000, osc_bps=9.5)
    t_eval = (ws_11z + 2100) * NS_PER_SEC
    sig_raw = tracker.estimate_sigma_1m_bps(t_eval, utc_hour=11, use_rv60_vol_floor=False)
    sig_floored = tracker.estimate_sigma_1m_bps(t_eval, utc_hour=11, use_rv60_vol_floor=True)
    assert sig_floored >= sig_raw + 0.5

    # DVOL blend raises sigma when DVOL > RV, and intel vetoes block IV spike / exhaustion / OBI
    sig_dvol = tracker.estimate_sigma_1m_bps(
        t_eval, utc_hour=11, use_rv60_vol_floor=True, dvol_1m_bps=16.0, dvol_vol_weight=0.35
    )
    assert sig_dvol > sig_floored

    params = Btc1hHarMrParams(
        entry_start_sec=1800.0,
        use_rv60_vol_floor=True,
        dvol_vol_weight=0.25,
        use_student_t_cdf=True,
        max_iv_rv_ratio=1.45,
        max_ret_5m_exhaustion_bps=45.0,
        max_perp_ofi_15m_chase=0.22,
        min_book_obi=-0.55,
        min_taker_ev=0.02,
        taker_slip_cap=0.02,
        odds_aware_sizing=True,
        kelly_fraction=0.25,
        order_size=10.0,
        max_net_shares=10.0,
    )
    sm = Btc1hHarMrStateMachine(
        "0x11z", ws_11z * NS_PER_SEC, (ws_11z + 3600) * NS_PER_SEC, params, tracker=tracker
    )
    sm.on_spot_tick(open_px * 1.0055, t_eval)
    good_up, good_dn = BookTop(0.75, 0.76, 100.0, 100.0), BookTop(0.24, 0.25, 100.0, 100.0)

    # 1) IV/RV spike veto
    sm.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t_eval, dvol_ts_ns=t_eval, dvol_1m_bps=14.0, iv_rv60_ratio=1.65)
    )
    assert sm.on_book_update(t_eval, good_up, good_dn) == []
    assert sm.blocked_by_reason["iv_rv_spike"] == 1

    # 2) 5m exhaustion chase veto
    sm.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t_eval, binance_ts_ns=t_eval, btc_ret_5m_bps=60.0)
    )
    assert sm.on_book_update(t_eval + NS_PER_SEC, good_up, good_dn) == []
    assert sm.blocked_by_reason["ret_5m_exhaustion"] == 1

    # 3) Clean snapshot fires PlaceTakerBuy and strictly respects ev_cap <= p_fair - min_taker_ev
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_eval,
            binance_ts_ns=t_eval,
            dvol_ts_ns=t_eval,
            dvol_1m_bps=10.0,
            iv_rv60_ratio=1.05,
            btc_ret_5m_bps=12.0,
            perp_ofi_15m=0.08,
        )
    )
    acts_ok = sm.on_book_update(t_eval + 2 * NS_PER_SEC, good_up, good_dn)
    assert len(acts_ok) == 1 and isinstance(acts_ok[0], PlaceTakerBuy)
    assert sm._last_fv is not None
    assert (
        effective_taker_ask(acts_ok[0].max_price, params.taker_fee_theta)
        <= sm._last_fv.p_up - params.min_taker_ev + 1e-9
    )


def test_pure_15m_asymmetric_coinbase_and_intel_vetoes_fail_open() -> None:
    ws_ns = 1_796_641_200 * NS_PER_SEC
    we_ns = ws_ns + 900 * NS_PER_SEC
    params = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        sl_enabled=False,
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.85,
        entry_max_price=0.96,
        min_lead_hold_sec=30.0,
        min_book_obi=-0.55,
        max_iv_rv_ratio=1.45,
        up_lead_min_cb_prem_z_4h=-1.0,
        odds_aware_sizing=True,
        order_size=10.0,
        max_net_shares=10.0,
    )
    sm = PurePolyStateMachine("0x15m", ws_ns, we_ns, params)
    t0 = ws_ns + 300 * NS_PER_SEC
    b_up = BookTop(0.89, 0.90, 80.0, 80.0)
    b_dn = BookTop(0.10, 0.11, 80.0, 80.0)
    # Seed hold timer (>= 30s)
    assert sm.on_book_update(t0, b_up, b_dn) == []

    # Coinbase discount blocks Up-lead
    t1 = t0 + 35 * NS_PER_SEC
    sm.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t1, coinbase_ts_ns=t1, cb_prem_z_4h=-1.45)
    )
    assert sm.on_book_update(t1, b_up, b_dn) == []
    assert sm.blocked_by_reason["cb_prem_discount"] == 1

    # Stale snapshot (> ttl) cleanly fails open and submits taker buy
    t2 = t1 + 400 * NS_PER_SEC
    acts = sm.on_book_update(t2, b_up, b_dn)
    assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
    assert acts[0].outcome == "Up"
    assert acts[0].shares <= 10.0


def test_4h_har_mr_eff_tau_config_and_intel_pg_persistence(
    tmp_path: Path,
    pg_dsn: str,
) -> None:
    # 4h eff_tau_min is strictly decreasing from 240m down to 0m
    assert eff_tau_min(0.0, duration_sec=14400.0) == pytest.approx(240.0)
    assert eff_tau_min(7200.0, duration_sec=14400.0) == pytest.approx(120.0)
    assert 0.0 < eff_tau_min(12600.0, duration_sec=14400.0) < 35.0
    assert eff_tau_min(14400.0, duration_sec=14400.0) == 0.0

    # Verify btc_4h_har_mr_live.json validates and loads into hybrid manifest
    p4h = load_params(REPO_ROOT / "config/research/btc_4h_har_mr_live.json")
    assert p4h.interval_mins == 240
    assert p4h.strategy_type == "btc_1h_har_mr"
    assert p4h.har_mr_1h is not None
    hp = Btc1hHarMrParams.model_validate(p4h.har_mr_1h)
    assert hp.skip_utc_hours == (0, 20, 21)
    assert hp.entry_start_sec == pytest.approx(7200.0)
    assert hp.dvol_vol_weight == pytest.approx(0.35)
    assert hp.use_student_t_cdf is True

    manifest = load_service_manifest(
        REPO_ROOT / "config/research/live_service_btc_hybrid_1h_har.json"
    )
    assert manifest.market_intel.enabled is True
    rt = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        assert rt.intel_hub is not None
        by_id = {str(s.strategy_id): s for s in rt.slots}
        assert "POLY-HAR-BTC4H" in by_id
        assert by_id["POLY-HAR-BTC4H"].mode == "live"
        assert by_id["POLY-HAR-BTC4H"].params.interval_mins == 240
    finally:
        rt.close()

    # Verify TradeStore persists intel_snapshots non-blockingly
    db_path = pg_dsn
    store = TradeStore(pg_dsn)
    try:
        hub = MarketIntelHub(MarketIntelConfig(enabled=True, record_interval_sec=5.0), store=store)
        hub.set_snapshot_for_test(
            MarketIntelSnapshot(
                ts_ns=1_796_641_200 * NS_PER_SEC,
                symbol="BTC",
                spot_close=47_500.0,
                perp_close=47_505.0,
                dvol_pct=78.5,
                dvol_1m_bps=10.8,
                iv_rv60_ratio=1.22,
                cb_prem_z_4h=-0.65,
            )
        )
        hub._maybe_persist_snapshot()
        store.flush()
    finally:
        store.close()

    from poly_mm import db as _db

    con = _db.connect(db_path)
    try:
        rows = con.execute(
            "SELECT symbol, spot_close, dvol_pct, iv_rv60_ratio, cb_prem_z_4h FROM intel_snapshots"
        ).fetchall()
    finally:
        con.close()
    assert len(rows) == 1
    assert rows[0][0] == "BTC"
    assert rows[0][2] == pytest.approx(78.5)
    assert rows[0][4] == pytest.approx(-0.65)


def test_vol_regime_governor_hysteresis_self_healing_and_strategy_reactions() -> None:
    """VolRegimeGovernor protects capital in EXTREME/ELEVATED vol and self-heals to NORMAL."""
    from poly_mm.almach_btc5m import AlmachBtc5mParams, AlmachBtc5mStateMachine
    from poly_mm.intel import VolRegimeGovernor
    from poly_mm.pricing import SpotTwapTracker
    from poly_mm.risk_allocator import (
        BetSizeMode,
        PersistedRiskState,
        PortfolioRiskConfig,
        RiskTier,
        StrategyPerformanceMetrics,
        evaluate_portfolio_risk,
    )

    gov = VolRegimeGovernor()
    assert gov.update(6.0, er_30m=0.20) == "NORMAL"
    assert gov.update(9.2, er_30m=0.20) == "ELEVATED"
    # Hysteresis: 8.5 stays ELEVATED (does not chatter!)
    assert gov.update(8.5, er_30m=0.20) == "ELEVATED"
    # High-vol choppy whipsaw (10.8 bp + ER 0.08) escalates to EXTREME
    assert gov.update(10.8, er_30m=0.08) == "EXTREME"
    # Hysteresis: 10.2 stays EXTREME
    assert gov.update(10.2, er_30m=0.20) == "EXTREME"
    # Cools below 10.0 -> self-heals to ELEVATED
    assert gov.update(9.5, er_30m=0.20) == "ELEVATED"
    # Cools below 8.0 -> self-heals all the way back to NORMAL!
    assert gov.update(7.8, er_30m=0.20) == "NORMAL"

    # Pure-15m in EXTREME vol blocks early 0.89 @ tau=500s, allows >=0.92 @ tau=250s,
    # and auto-recovers back to normal 0.86 @ full size when vol returns to NORMAL!
    ws_ns = 1_796_641_200 * NS_PER_SEC
    we_ns = ws_ns + 900 * NS_PER_SEC
    p15 = PurePolyParams.for_interval(
        15,
        entry_mode="taker_fak",
        sl_enabled=False,
        entry_start_sec=240.0,
        entry_cutoff_sec=120.0,
        entry_min_price=0.85,
        entry_max_price=0.96,
        min_lead_hold_sec=30.0,
        order_size=10.0,
        max_net_shares=10.0,
        vol_regime_adapt_enabled=True,
    )
    sm15 = PurePolyStateMachine("0x15v", ws_ns, we_ns, p15)
    t0 = ws_ns + 360 * NS_PER_SEC
    b89 = (BookTop(0.88, 0.89, 80.0, 80.0), BookTop(0.11, 0.12, 80.0, 80.0))
    assert sm15.on_book_update(t0, *b89) == []  # seed hold timer

    t1 = t0 + 40 * NS_PER_SEC  # tau=500s > 300s
    sm15.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t1, binance_ts_ns=t1, eff_vol_bps=12.5, vol_regime="EXTREME")
    )
    assert sm15.on_book_update(t1, *b89) == []
    assert sm15.blocked_by_reason["vol_regime_wait_endgame"] == 1

    # Self-heal to NORMAL -> immediately allows 0.89 @ full 10sh!
    t2 = t1 + 5 * NS_PER_SEC
    sm15.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t2, binance_ts_ns=t2, eff_vol_bps=6.5, vol_regime="NORMAL")
    )
    acts15 = sm15.on_book_update(t2, *b89)
    assert len(acts15) == 1 and isinstance(acts15[0], PlaceTakerBuy)
    assert acts15[0].shares == pytest.approx(10.0)

    # Almach-5m in EXTREME vol raises floor 0.85 -> 0.90 (blocks 0.86, allows 0.91 @ 5sh)
    class _V:
        sigma_1s = 10.0 / 1e4 / math.sqrt(60.0)
        sigma_1m_bps = 10.0

    sm5 = AlmachBtc5mStateMachine(
        condition_id="0x5v",
        window_start_ns=ws_ns,
        window_end_ns=ws_ns + 300 * NS_PER_SEC,
        params=AlmachBtc5mParams(
            mode_a_entry_mode="taker_fak",
            mode_a_min_price=0.85,
            mode_a_max_price=0.97,
            order_size=10.0,
            max_net_shares=10.0,
            vol_regime_adapt_enabled=True,
        ),
        twap_tracker=SpotTwapTracker(window_sec=60.0),
        vol_estimator=_V(),  # type: ignore[arg-type]
    )
    sm5.set_spot_open(50_000.0)
    t5 = ws_ns + 120 * NS_PER_SEC
    sm5.on_spot_tick(50_300.0, t5)
    sm5.set_intel_snapshot(
        MarketIntelSnapshot(ts_ns=t5, binance_ts_ns=t5, eff_vol_bps=12.5, vol_regime="EXTREME")
    )
    assert sm5.decide(t5, BookTop(0.85, 0.86, 50, 50), BookTop(0.14, 0.15, 50, 50)) == []
    acts5 = sm5.decide(
        t5 + NS_PER_SEC, BookTop(0.90, 0.91, 50, 50), BookTop(0.09, 0.10, 50, 50)
    )
    assert len(acts5) == 1 and isinstance(acts5[0], PlaceTakerBuy)
    assert acts5[0].shares == pytest.approx(5.0)

    # Risk allocator intraday self-healing: SMALL_LOSS recovers to PROFIT once net+rolling > 0,
    # while DEMOTED_PAPER remains strictly locked until 06:00!
    cfg = PortfolioRiskConfig(
        upgrades_only_at_daily_maintenance=True,
        allow_intraday_small_loss_recovery=True,
        cash_reserve_pct=0.30,
    )
    prev = {
        "S_HEAL": PersistedRiskState(
            strategy_id="S_HEAL",
            tier=RiskTier.SMALL_LOSS,
            allocated_budget_pct=0.06,
            bet_size_mode=BetSizeMode.MIN_FLOOR,
            risk_scale=0.5,
            reason="small_loss_earlier",
            updated_at_utc="2026-12-08T01:00:00+00:00",
        ),
        "S_DEMOTED": PersistedRiskState(
            strategy_id="S_DEMOTED",
            tier=RiskTier.DEMOTED_PAPER,
            allocated_budget_pct=0.0,
            bet_size_mode=BetSizeMode.PAPER_ONLY,
            risk_scale=0.0,
            reason="major_loss",
            updated_at_utc="2026-12-08T01:00:00+00:00",
            demoted_at_utc="2026-12-08T01:00:00+00:00",
        ),
    }
    plan = evaluate_portfolio_risk(
        [
            StrategyPerformanceMetrics(
                strategy_id="S_HEAL",
                label="Heal",
                base_weight_pct=0.22,
                trades=6,
                wins=5,
                losses=1,
                net_pnl=2.5,
                total_cost=40.0,
                rolling_trades=6,
                rolling_wins=5,
                rolling_losses=1,
                rolling_pnl=2.5,
                rolling_cost=40.0,
            ),
            StrategyPerformanceMetrics(
                strategy_id="S_DEMOTED",
                label="Demoted",
                base_weight_pct=0.15,
                trades=6,
                wins=1,
                losses=5,
                net_pnl=-15.0,
                total_cost=50.0,
                paper_trades_since_demotion=12,
                paper_wins_since_demotion=12,
                paper_pnl_since_demotion=6.0,
                paper_cost_since_demotion=60.0,
            ),
        ],
        previous_states=prev,
        wallet_equity_usdc=140.0,
        config=cfg,
        allow_upgrades=False,
    )
    assert plan.decisions["S_HEAL"].tier == RiskTier.PROFIT
    assert plan.decisions["S_HEAL"].allocated_budget_pct >= 0.20
    assert plan.decisions["S_DEMOTED"].tier == RiskTier.DEMOTED_PAPER

