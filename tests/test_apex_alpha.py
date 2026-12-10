"""Unit and integration tests for ApexAlpha strategy, calibrated Kelly, and paper wiring."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm.apex_alpha import ApexAlphaParams, ApexAlphaStateMachine
from poly_mm.config import BuyOnlyMMConfig, load_params
from poly_mm.har_mr_1h import (
    MS_PER_MIN,
    NS_PER_MS,
    NS_PER_SEC,
    Closed1mBar,
    HarMr1hTracker,
    effective_taker_ask,
)
from poly_mm.intel import (
    MarketIntelSnapshot,
    compute_calibrated_kelly_shares,
    student_t_cdf_df12,
)
from poly_mm.service import build_multi_strategy_runtime, load_service_manifest
from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy, WindowPhase
from poly_mm.strategies.apex_alpha import ApexAlphaStrategy, PaperApexAlphaStrategy
from poly_mm.strategies.registry import default_registry

REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = REPO_ROOT / "config" / "research"
T0_NS = 1_765_200_000 * NS_PER_SEC  # 2025-12-08 13:20:00 UTC (hour 13, not in skip hours)


def _student_t_pdf(x: float, df: int = 12) -> float:
    coef = math.gamma(0.5 * (df + 1)) / (math.sqrt(df * math.pi) * math.gamma(0.5 * df))
    return coef * (1.0 + (x * x) / df) ** (-0.5 * (df + 1))


def _numerical_t12_cdf(z: float, n_steps: int = 4000) -> float:
    """High-precision composite Simpson integration of Student-t(df=12) from 0 to z."""
    if z == 0.0:
        return 0.5
    sign = 1.0 if z > 0.0 else -1.0
    b = abs(z)
    h = b / n_steps
    acc = _student_t_pdf(0.0, 12) + _student_t_pdf(b, 12)
    for i in range(1, n_steps):
        w = 4.0 if i % 2 == 1 else 2.0
        acc += w * _student_t_pdf(i * h, 12)
    integral = acc * h / 3.0
    return 0.5 + sign * integral


# ======================================================================
# 1. Student-t(df=12) CDF & Calibrated Kelly Sizer Math
# ======================================================================


@pytest.mark.parametrize("z", [-6.0, -3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0, 6.0])
def test_student_t_cdf_df12_matches_numerical_integration_to_1e12(z: float) -> None:
    exact = student_t_cdf_df12(z)
    ref = _numerical_t12_cdf(z, n_steps=4000)
    assert abs(exact - ref) < 1e-12


def test_calibrated_kelly_scales_up_underdogs_and_down_favorites() -> None:
    sh_udog = compute_calibrated_kelly_shares(
        equity_usdc=100.0,
        free_usdc=100.0,
        peak_equity_usdc=100.0,
        ask=0.32,
        ask_size=100.0,
        p_model=0.45,
        taker_fee_theta=0.05,
        kelly_fraction=0.25,
        edge_shrink=0.65,
        edge_cap=0.075,
        is_underdog=True,
    )
    sh_fav = compute_calibrated_kelly_shares(
        equity_usdc=100.0,
        free_usdc=100.0,
        peak_equity_usdc=100.0,
        ask=0.80,
        ask_size=100.0,
        p_model=0.86,
        taker_fee_theta=0.01,
        kelly_fraction=0.25,
        edge_shrink=0.65,
        edge_cap=0.095,
        is_underdog=False,
    )
    assert sh_udog >= 8.0
    assert sh_fav >= 5.0
    assert sh_udog > sh_fav


def test_calibrated_kelly_adverse_selection_cap_reduces_extreme_ev_underdog() -> None:
    sh_moderate = compute_calibrated_kelly_shares(
        equity_usdc=200.0,
        free_usdc=200.0,
        peak_equity_usdc=200.0,
        ask=0.30,
        ask_size=200.0,
        p_model=0.43,  # raw_ev ~= 0.1195 <= 0.16
        taker_fee_theta=0.05,
        edge_cap=0.075,
        adverse_ev_threshold=0.16,
        adverse_ev_floor=0.035,
        is_underdog=True,
    )
    sh_extreme = compute_calibrated_kelly_shares(
        equity_usdc=200.0,
        free_usdc=200.0,
        peak_equity_usdc=200.0,
        ask=0.30,
        ask_size=200.0,
        p_model=0.58,  # raw_ev ~= 0.2695 > 0.16 -> adverse-selection floor 0.035
        taker_fee_theta=0.05,
        edge_cap=0.075,
        adverse_ev_threshold=0.16,
        adverse_ev_floor=0.035,
        is_underdog=True,
    )
    assert sh_moderate > sh_extreme > 0.0


def test_calibrated_kelly_cppi_drawdown_brake_and_liquidity_caps() -> None:
    kwargs: dict[str, Any] = {
        "free_usdc": 400.0,
        "ask": 0.35,
        "ask_size": 100.0,
        "p_model": 0.48,
        "taker_fee_theta": 0.05,
        "max_order_shares": 40.0,
        "is_underdog": True,
    }
    s_0 = compute_calibrated_kelly_shares(equity_usdc=400.0, peak_equity_usdc=400.0, **kwargs)
    s_10 = compute_calibrated_kelly_shares(equity_usdc=360.0, peak_equity_usdc=400.0, **kwargs)
    s_16 = compute_calibrated_kelly_shares(equity_usdc=336.0, peak_equity_usdc=400.0, **kwargs)
    s_25 = compute_calibrated_kelly_shares(equity_usdc=300.0, peak_equity_usdc=400.0, **kwargs)
    assert s_0 > s_10 > s_16 > s_25 >= 5.0
    # Deep CPPI drawdown on small equity drops below 0.015 min-risk threshold -> 0.0
    assert (
        compute_calibrated_kelly_shares(
            equity_usdc=150.0,
            peak_equity_usdc=200.0,
            free_usdc=150.0,
            ask=0.35,
            ask_size=100.0,
            p_model=0.48,
            taker_fee_theta=0.05,
            is_underdog=True,
        )
        == 0.0
    )

    # Liquidity ask_size cap
    s_liq = compute_calibrated_kelly_shares(
        equity_usdc=200.0,
        free_usdc=200.0,
        peak_equity_usdc=200.0,
        ask=0.35,
        ask_size=7.4,
        p_model=0.48,
        taker_fee_theta=0.05,
    )
    assert s_liq == 7.0

    # Thin ask_size < min_order_shares -> 0.0
    s_thin = compute_calibrated_kelly_shares(
        equity_usdc=200.0,
        free_usdc=200.0,
        peak_equity_usdc=200.0,
        ask=0.35,
        ask_size=3.5,
        p_model=0.48,
        taker_fee_theta=0.05,
    )
    assert s_thin == 0.0

    # Negative EV -> 0.0
    assert (
        compute_calibrated_kelly_shares(
            equity_usdc=100.0,
            free_usdc=100.0,
            peak_equity_usdc=100.0,
            ask=0.40,
            ask_size=50.0,
            p_model=0.39,
            taker_fee_theta=0.05,
        )
        == 0.0
    )


# ======================================================================
# 2. Mandatory Safety Guards & Hold-to-Settlement Invariant
# ======================================================================


def test_hard_price_floor_and_mandatory_safety_guards() -> None:
    with pytest.raises(ValueError):
        ApexAlphaParams(entry_min_price=0.10)

    params = ApexAlphaParams(
        sleeve_mode="convex_dislocation",
        interval_mins=15,
        entry_start_sec=45.0,
        entry_cutoff_sec=90.0,
        entry_min_price=0.18,
        entry_max_price=0.48,
        max_book_frozen_sec=20.0,
        min_book_updates_before_entry=2,
    )
    sm = ApexAlphaStateMachine("cid-guards", T0_NS, T0_NS + 900 * NS_PER_SEC, params)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(99_920.0, T0_NS + 30 * NS_PER_SEC)
    sm.on_spot_tick(99_960.0, T0_NS + 60 * NS_PER_SEC)

    # First quote inside window (< min_book_updates_before_entry=2) -> book_frozen
    b_up = BookTop(bid=0.34, ask=0.35, bid_size=50.0, ask_size=50.0)
    b_dn = BookTop(bid=0.65, ask=0.66, bid_size=50.0, ask_size=50.0)
    assert sm.on_book_update(T0_NS + 60 * NS_PER_SEC, b_up, b_dn) == []
    assert sm.blocked_by_reason.get("book_frozen", 0) >= 1

    # Unchanged quote 25s later (> 20s frozen guard) -> still book_frozen
    sm.on_spot_tick(99_960.0, T0_NS + 85 * NS_PER_SEC)
    assert sm.on_book_update(T0_NS + 85 * NS_PER_SEC, b_up, b_dn) == []
    assert sm.blocked_by_reason.get("book_frozen", 0) >= 2

    # Complement desync (up_ask + dn_ask = 0.85 < 0.94) -> blocked
    sm.on_spot_tick(99_960.0, T0_NS + 86 * NS_PER_SEC)
    desync_up = BookTop(bid=0.33, ask=0.34, bid_size=50.0, ask_size=50.0)
    desync_dn = BookTop(bid=0.50, ask=0.51, bid_size=50.0, ask_size=50.0)
    assert sm.on_book_update(T0_NS + 86 * NS_PER_SEC, desync_up, desync_dn) == []
    assert sm.blocked_by_reason.get("complement_desync", 0) >= 1

    # Wide spread (> 0.04) -> blocked
    sm.on_spot_tick(99_960.0, T0_NS + 87 * NS_PER_SEC)
    wide_up = BookTop(bid=0.28, ask=0.34, bid_size=50.0, ask_size=50.0)
    wide_dn = BookTop(bid=0.65, ask=0.67, bid_size=50.0, ask_size=50.0)
    assert sm.on_book_update(T0_NS + 87 * NS_PER_SEC, wide_up, wide_dn) == []
    assert sm.blocked_by_reason.get("wide_spread", 0) >= 1

    # Stale spot (> 5s) -> spot_stale
    b_up2 = BookTop(bid=0.33, ask=0.34, bid_size=50.0, ask_size=50.0)
    b_dn2 = BookTop(bid=0.66, ask=0.67, bid_size=50.0, ask_size=50.0)
    assert sm.on_book_update(T0_NS + 95 * NS_PER_SEC, b_up2, b_dn2) == []
    assert sm.blocked_by_reason.get("spot_stale", 0) >= 1


def test_convex_dislocation_anti_chase_2tranche_scaling_and_hold_to_settlement() -> None:
    params = ApexAlphaParams(
        sleeve_mode="convex_dislocation",
        interval_mins=15,
        entry_start_sec=45.0,
        entry_cutoff_sec=90.0,
        entry_min_price=0.18,
        entry_max_price=0.48,
        vol_mode="rv60_dvol_65_35",
        vol_mult=1.20,
        min_taker_ev=0.07,
        max_taker_ev=0.22,
        min_impulse_bps=2.0,
        pure_dislocation_ev=0.095,
        max_side_spot_ofi_15m=0.02,
        max_side_spot_ofi_5m=0.04,
        max_entries_per_window=2,
        scale_min_drop=0.09,
        max_window_risk_pct=0.16,
        taker_slip_cap=0.04,
        slip_ev_fraction=0.45,
        min_post_slip_ev=0.025,
    )
    sm = ApexAlphaStateMachine("cid-conv", T0_NS, T0_NS + 900 * NS_PER_SEC, params)
    sm.set_bankroll_context(100.0, 100.0, 100.0)
    sm.set_spot_open(100_000.0)

    # Seed spot history with upward snap-back (+4 bps over 10s)
    sm.on_spot_tick(99_940.0, T0_NS + 50 * NS_PER_SEC)
    sm.on_spot_tick(99_980.0, T0_NS + 62 * NS_PER_SEC)

    # First quote warms up the book
    b_up0 = BookTop(bid=0.39, ask=0.40, bid_size=80.0, ask_size=80.0)
    b_dn0 = BookTop(bid=0.60, ask=0.61, bid_size=80.0, ask_size=80.0)
    assert sm.on_book_update(T0_NS + 50 * NS_PER_SEC, b_up0, b_dn0) == []

    # Fresh intel with chasing spot_ofi_15m = +0.08 (> 0.02) blocks Up entry
    chase_intel = MarketIntelSnapshot(
        ts_ns=T0_NS + 60 * NS_PER_SEC,
        binance_ts_ns=T0_NS + 60 * NS_PER_SEC,
        dvol_ts_ns=T0_NS + 60 * NS_PER_SEC,
        spot_rv_60m_bps=10.0,
        dvol_1m_bps=10.0,
        spot_ofi_15m=0.08,
        spot_ofi_5m=0.01,
    )
    sm.set_intel_snapshot(chase_intel)
    b_up1 = BookTop(bid=0.35, ask=0.36, bid_size=80.0, ask_size=80.0)
    b_dn1 = BookTop(bid=0.64, ask=0.65, bid_size=80.0, ask_size=80.0)
    assert sm.on_book_update(T0_NS + 62 * NS_PER_SEC, b_up1, b_dn1) == []
    assert sm.blocked_by_reason.get("chase_spot_ofi_15m", 0) >= 1

    # Exhausted counter-flow intel (spot_ofi_15m = -0.05 <= 0.02) allows Tranche 1
    good_intel = MarketIntelSnapshot(
        ts_ns=T0_NS + 63 * NS_PER_SEC,
        binance_ts_ns=T0_NS + 63 * NS_PER_SEC,
        dvol_ts_ns=T0_NS + 63 * NS_PER_SEC,
        spot_rv_60m_bps=10.0,
        dvol_1m_bps=10.0,
        spot_ofi_15m=-0.05,
        spot_ofi_5m=-0.02,
    )
    sm.set_intel_snapshot(good_intel)
    sm.on_spot_tick(99_985.0, T0_NS + 64 * NS_PER_SEC)
    acts1 = sm.on_book_update(T0_NS + 64 * NS_PER_SEC, b_up1, b_dn1)
    assert len(acts1) == 1
    act1 = acts1[0]
    assert isinstance(act1, PlaceTakerBuy)
    assert act1.outcome == "Up"
    assert act1.intent == OrderIntent.BUILD
    assert act1.shares >= 5.0
    assert b_up1.ask <= act1.max_price <= b_up1.ask + params.taker_slip_cap + 1e-9

    # Fill Tranche 1
    fee1 = act1.shares * 0.05 * 0.36 * 0.64
    sm.on_fill(
        "Up",
        act1.shares,
        0.36,
        True,
        T0_NS + 64 * NS_PER_SEC,
        fee=fee1,
        client_order_id="O1",
    )
    sm.set_bankroll_context(100.0, 100.0 - (act1.shares * 0.36 + fee1), 100.0)

    # Hold-to-settlement invariant: even when Up rallies to 0.92 (Down = 0.08), NEVER emit TP_LOCK
    sm.on_spot_tick(100_400.0, T0_NS + 200 * NS_PER_SEC)
    rally_up = BookTop(bid=0.91, ask=0.92, bid_size=80.0, ask_size=80.0)
    rally_dn = BookTop(bid=0.08, ask=0.09, bid_size=80.0, ask_size=80.0)
    assert sm.on_book_update(T0_NS + 200 * NS_PER_SEC, rally_up, rally_dn) == []

    # Insufficient dip (< 9c cheaper: 0.30 vs 0.36) -> blocked
    sm.on_spot_tick(99_870.0, T0_NS + 250 * NS_PER_SEC)
    sm.on_spot_tick(99_900.0, T0_NS + 262 * NS_PER_SEC)
    dip_small_up = BookTop(bid=0.29, ask=0.30, bid_size=80.0, ask_size=80.0)
    dip_small_dn = BookTop(bid=0.70, ask=0.71, bid_size=80.0, ask_size=80.0)
    assert sm.on_book_update(T0_NS + 262 * NS_PER_SEC, dip_small_up, dip_small_dn) == []
    assert sm.blocked_by_reason.get("scale_drop_insufficient", 0) >= 1

    # Deep dip (>= 9c cheaper: 0.25 vs 0.36) -> Tranche 2 on SAME side, bounded by 16% window risk
    dip_deep_up = BookTop(bid=0.24, ask=0.25, bid_size=80.0, ask_size=80.0)
    dip_deep_dn = BookTop(bid=0.75, ask=0.76, bid_size=80.0, ask_size=80.0)
    acts2 = sm.on_book_update(T0_NS + 263 * NS_PER_SEC, dip_deep_up, dip_deep_dn)
    assert len(acts2) == 1
    act2 = acts2[0]
    assert isinstance(act2, PlaceTakerBuy)
    assert act2.outcome == "Up"
    assert act2.intent == OrderIntent.BUILD
    c_eff2 = effective_taker_ask(0.25, 0.05)
    assert sm._window_cost_usdc + act2.shares * c_eff2 <= 16.0 + 1e-6

    sm.on_fill(
        "Up",
        act2.shares,
        0.25,
        True,
        T0_NS + 263 * NS_PER_SEC,
        fee=0.1,
        client_order_id="O2",
    )
    assert sm.entries_count == 2
    # 3rd entry blocked by max_entries
    assert sm.on_book_update(T0_NS + 265 * NS_PER_SEC, dip_deep_up, dip_deep_dn) == []
    assert sm.blocked_by_reason.get("max_entries", 0) >= 1

    # Window end transitions cleanly
    assert sm.on_window_end(T0_NS + 900 * NS_PER_SEC) == []
    assert sm.phase == WindowPhase.EXPIRED


def test_calibrated_har_fav_and_open_fav_momentum_sleeves() -> None:
    # 1. Calibrated HAR Fav (1h)
    p1h = load_params(RESEARCH_DIR / "btc_1h_apex_alpha_paper.json")
    ap1h = ApexAlphaParams(**(p1h.apex_alpha or {}))
    # Window starting at 13:00 UTC (not in [0, 8, 16])
    t_13 = 1_765_198_800 * NS_PER_SEC
    sm1h = ApexAlphaStateMachine("cid-1h", t_13, t_13 + 3600 * NS_PER_SEC, ap1h)
    sm1h.set_bankroll_context(100.0, 100.0, 100.0)
    sm1h.set_spot_open(100_000.0)
    sm1h.on_spot_tick(100_450.0, t_13 + 1500 * NS_PER_SEC)
    sm1h.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_13 + 1500 * NS_PER_SEC,
            binance_ts_ns=t_13 + 1500 * NS_PER_SEC,
            dvol_ts_ns=t_13 + 1500 * NS_PER_SEC,
            coinbase_ts_ns=t_13 + 1500 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
            spot_ofi_15m=0.01,
            cb_prem_z_4h=0.3,
            btc_ret_5m_bps=12.0,
        )
    )
    b_up_a = BookTop(bid=0.69, ask=0.70, bid_size=50.0, ask_size=50.0)
    b_dn_a = BookTop(bid=0.30, ask=0.31, bid_size=50.0, ask_size=50.0)
    assert sm1h.on_book_update(t_13 + 1500 * NS_PER_SEC, b_up_a, b_dn_a) == []  # warmup #1
    b_up_b = BookTop(bid=0.70, ask=0.71, bid_size=50.0, ask_size=50.0)
    b_dn_b = BookTop(bid=0.29, ask=0.30, bid_size=50.0, ask_size=50.0)
    acts_1h = sm1h.on_book_update(t_13 + 1501 * NS_PER_SEC, b_up_b, b_dn_b)
    assert len(acts_1h) == 1
    assert isinstance(acts_1h[0], PlaceTakerBuy)
    assert acts_1h[0].outcome == "Up"
    assert acts_1h[0].shares >= 5.0

    # Skip UTC hour 0 blocks entry
    t_00 = 1_765_152_000 * NS_PER_SEC
    sm1h_skip = ApexAlphaStateMachine("cid-1h-00", t_00, t_00 + 3600 * NS_PER_SEC, ap1h)
    sm1h_skip.set_spot_open(100_000.0)
    sm1h_skip.on_spot_tick(100_450.0, t_00 + 1500 * NS_PER_SEC)
    assert sm1h_skip.on_book_update(t_00 + 1500 * NS_PER_SEC, b_up_a, b_dn_a) == []
    assert sm1h_skip.blocked_by_reason.get("skip_utc_hour", 0) >= 1

    # 2. ETH 5m Open Favorite Momentum
    p_eth = load_params(RESEARCH_DIR / "eth_5m_apex_alpha_paper.json")
    ap_eth = ApexAlphaParams(**(p_eth.apex_alpha or {}))
    sm_eth = ApexAlphaStateMachine("cid-eth5m", T0_NS, T0_NS + 300 * NS_PER_SEC, ap_eth)
    sm_eth.set_bankroll_context(100.0, 100.0, 100.0)
    sm_eth.on_spot_tick(3_000.0, T0_NS + 2 * NS_PER_SEC)
    eth_up = BookTop(bid=0.61, ask=0.62, bid_size=40.0, ask_size=40.0)
    eth_dn = BookTop(bid=0.38, ask=0.39, bid_size=40.0, ask_size=40.0)
    # Allowed on very first quote within 18s
    acts_eth = sm_eth.on_book_update(T0_NS + 3 * NS_PER_SEC, eth_up, eth_dn)
    assert len(acts_eth) == 1
    assert isinstance(acts_eth[0], PlaceTakerBuy)
    assert acts_eth[0].outcome == "Up"
    assert 5.0 <= acts_eth[0].shares <= 15.0
    assert acts_eth[0].max_price == pytest.approx(0.63)

    # After 18s cutoff -> blocked
    sm_eth_late = ApexAlphaStateMachine("cid-eth5m-late", T0_NS, T0_NS + 300 * NS_PER_SEC, ap_eth)
    sm_eth_late.on_spot_tick(3_000.0, T0_NS + 20 * NS_PER_SEC)
    assert sm_eth_late.on_book_update(T0_NS + 20 * NS_PER_SEC, eth_up, eth_dn) == []
    assert sm_eth_late.blocked_by_reason.get("entry_cutoff", 0) >= 1


# ======================================================================
# 3. Registry, Protocol Conformance, Paper StrategyId & Manifest Dry-Run
# ======================================================================


def test_apex_alpha_registry_protocol_compliance_and_paper_manifest() -> None:
    registry = default_registry()
    assert registry.has("apex_alpha")
    report = registry.validate_protocols("apex_alpha")
    assert report.conforms_all is True
    assert report.shadow_conforms_all is True

    # Validate all 4 JSON configs and the 4-slot paper manifest
    manifest = load_service_manifest(RESEARCH_DIR / "paper_service_apex_alpha.json")
    assert manifest.base_latency_ms == 400
    assert manifest.cancel_latency_ms == 550
    assert manifest.market_intel.enabled is True
    assert manifest.market_intel.symbol == "BTC"
    assert "ETH" in manifest.market_intel.extra_symbols
    assert len(manifest.enabled_strategies) == 3

    runtime = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        assert runtime.base_latency_ms == 400
        assert runtime.cancel_latency_ms == 550
        assert len(runtime.slots) == 3
        expected_ids = [
            "POLY-PAPER-APEX-BTC15M",
            "POLY-PAPER-APEX-BTC1H",
            "POLY-PAPER-APEX-BTC4H",
        ]
        assert [str(s.strategy_id) for s in runtime.slots] == expected_ids
        for slot in runtime.slots:
            assert isinstance(slot.strategy, PaperApexAlphaStrategy)
            assert isinstance(slot.strategy, ApexAlphaStrategy)
    finally:
        runtime.close()


def test_paper_apex_alpha_stamps_strategy_id_and_injects_live_bankroll(tmp_path: Path) -> None:
    params = load_params(RESEARCH_DIR / "btc_15m_apex_alpha_paper.json")
    mock_store = MagicMock()
    mock_store.dsn = None
    mock_store.query_target_stats.return_value = (0, 0, 0.0)

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=params,
        store=mock_store,
        har_mr_tracker=HarMr1hTracker(),
        strategy_id=StrategyId("POLY-PAPER-APEX-BTC15M"),
    )
    strat = PaperApexAlphaStrategy(
        cfg,
        base_latency_ms=400,
        cancel_latency_ms=550,
        data_dir=tmp_path,
        initial_bankroll_usdc=150.0,
        enable_store=False,
        use_binance_feed=True,
    )
    mock_store.query_target_stats.assert_called_once()
    assert mock_store.query_target_stats.call_args.kwargs["strategy_id"] == "POLY-PAPER-APEX-BTC15M"

    sm = strat._create_state_machine(
        condition_id="cid-bankroll",
        window_start_ns=T0_NS,
        window_end_ns=T0_NS + 900 * NS_PER_SEC,
    )
    assert isinstance(sm, ApexAlphaStateMachine)
    assert sm._equity_usdc == pytest.approx(150.0)
    assert sm._free_usdc == pytest.approx(150.0)
    assert sm._peak_equity_usdc == pytest.approx(150.0)

    # Simulate realized profit -> peak equity advances -> loss -> CPPI sees exact drawdown
    strat.ledger.realized_pnl = 50.0
    strat.ledger.peak_pnl = 50.0
    eq_up, free_up = strat._sizing_balances() or (0.0, 0.0)
    peak_up = strat._sizing_peak_equity_usdc(eq_up)
    assert eq_up == pytest.approx(200.0)
    assert peak_up == pytest.approx(200.0)

    strat.ledger.realized_pnl = 20.0  # equity=170 vs peak=200 (15% DD)
    eq_dd, free_dd = strat._sizing_balances() or (0.0, 0.0)
    peak_dd = strat._sizing_peak_equity_usdc(eq_dd)
    assert eq_dd == pytest.approx(170.0)
    assert peak_dd == pytest.approx(200.0)
    sm.set_bankroll_context(eq_dd, free_dd, peak_dd)
    assert sm._equity_usdc == pytest.approx(170.0)
    assert sm._peak_equity_usdc == pytest.approx(200.0)

    # Confirm settle_window stamps exact strategy_id on record_window_result
    ctx = MagicMock()
    ctx.condition_id = "cid-settle"
    ctx.sm = sm
    ctx.resolved_winner = "Up"
    ctx.resolution_source = "instrument_close"
    ctx.canonical_spot_open = 100_000.0
    strat._resolve_window_winner = lambda _c: ("Up", "instrument_close", 100_000.0, 100_100.0)  # type: ignore[method-assign]
    strat._settle_window(ctx, T0_NS + 901 * NS_PER_SEC)
    mock_store.record_window_result.assert_called_once()
    assert (
        mock_store.record_window_result.call_args.kwargs["strategy_id"]
        == "POLY-PAPER-APEX-BTC15M"
    )
    assert (
        mock_store.record_window_result.call_args.kwargs["sub_mode"]
        == "convex_dislocation"
    )


def test_apex_alpha_fak_rejection_exponential_backoff() -> None:
    params = ApexAlphaParams(sleeve_mode="convex_dislocation", interval_mins=15)
    sm = ApexAlphaStateMachine("cid-bo", T0_NS, T0_NS + 900 * NS_PER_SEC, params)
    sm.on_taker_submitted("O-1", T0_NS + 60 * NS_PER_SEC, shares=8.0, intent=OrderIntent.BUILD)
    sm.on_order_rejected(
        "O-1",
        reason="FAK no orders found to match",
        ts_ns=T0_NS + 60 * NS_PER_SEC,
    )
    assert sm._build_rej_count == 1
    assert sm._build_backoff_until_ns == T0_NS + 60 * NS_PER_SEC + 250 * NS_PER_MS
    sm.on_order_rejected("O-2", reason="no_match", ts_ns=T0_NS + 61 * NS_PER_SEC)
    assert sm._build_rej_count == 2
    assert sm._build_backoff_until_ns == T0_NS + 61 * NS_PER_SEC + 500 * NS_PER_MS


def test_apex_alpha_vol_modes_stale_fail_open_pure_dislocation_and_4h_config() -> None:
    # 1. Pure dislocation path (no 10s impulse) + stale intel fail-open + dynamic slip cap pullback
    params = ApexAlphaParams(
        sleeve_mode="convex_dislocation",
        interval_mins=15,
        entry_start_sec=45.0,
        entry_cutoff_sec=90.0,
        vol_mode="dvol_heavy",
        vol_mult=1.0,
        min_taker_ev=0.07,
        max_taker_ev=0.22,
        min_impulse_bps=5.0,
        pure_dislocation_ev=0.095,
        max_side_spot_ofi_15m=0.02,
        max_side_spot_ofi_5m=0.04,
        taker_slip_cap=0.04,
        slip_ev_fraction=0.45,
        min_post_slip_ev=0.08,
    )
    sm = ApexAlphaStateMachine("cid-pure", T0_NS, T0_NS + 900 * NS_PER_SEC, params)
    sm.set_bankroll_context(100.0, 100.0, 100.0)
    sm.set_spot_open(100_000.0)
    # Flat spot (0 bps impulse < 5 bps) so ONLY pure_dislocation_ev can trigger
    sm.on_spot_tick(99_990.0, T0_NS + 50 * NS_PER_SEC)
    sm.on_spot_tick(99_990.0, T0_NS + 62 * NS_PER_SEC)

    # Stale intel (> 180s old) with toxic OFI must fail-open AND fall back to HAR/default vol
    stale_ts = T0_NS - 200 * NS_PER_SEC
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=stale_ts,
            binance_ts_ns=stale_ts,
            dvol_ts_ns=stale_ts,
            spot_rv_60m_bps=12.0,
            dvol_1m_bps=14.0,
            spot_ofi_15m=0.25,
            spot_ofi_5m=0.25,
        )
    )
    b0_up = BookTop(bid=0.38, ask=0.39, bid_size=80.0, ask_size=80.0)
    b0_dn = BookTop(bid=0.61, ask=0.62, bid_size=80.0, ask_size=80.0)
    assert sm.on_book_update(T0_NS + 50 * NS_PER_SEC, b0_up, b0_dn) == []

    # p_up ~= 0.49 vs ask=0.37 -> raw_ev ~= 0.108 >= 0.095 (pure dislocation triggers)
    b1_up = BookTop(bid=0.36, ask=0.37, bid_size=80.0, ask_size=80.0)
    b1_dn = BookTop(bid=0.63, ask=0.64, bid_size=80.0, ask_size=80.0)
    acts = sm.on_book_update(T0_NS + 62 * NS_PER_SEC, b1_up, b1_dn)
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceTakerBuy)
    assert sm._last_fv is not None and sm._last_fv.vol_source == "har_fallback"
    # Verify post-slip EV respects min_post_slip_ev pullback
    post_ev = sm._last_fv.p_up - effective_taker_ask(acts[0].max_price, params.taker_fee_theta)
    assert post_ev >= params.min_post_slip_ev - 1e-9 or acts[0].max_price == pytest.approx(0.37)

    # 2. Fresh dvol_heavy & har_blend vol blending
    fresh_ts = T0_NS + 65 * NS_PER_SEC
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=fresh_ts,
            binance_ts_ns=fresh_ts,
            dvol_ts_ns=fresh_ts,
            spot_rv_60m_bps=10.0,
            dvol_1m_bps=16.0,
        )
    )
    sig_clamped, _, vol_src = sm._compute_sigma_1m_bps(fresh_ts)
    assert vol_src == "dvol_heavy"
    assert sig_clamped == pytest.approx(13.0)

    sm_hb = ApexAlphaStateMachine(
        "cid-hb",
        T0_NS,
        T0_NS + 900 * NS_PER_SEC,
        ApexAlphaParams(vol_mode="har_blend", dvol_vol_weight=0.25, default_sigma_1m_bps=8.0),
    )
    sm_hb.set_intel_snapshot(sm._intel)
    sig_hb, _, src_hb = sm_hb._compute_sigma_1m_bps(fresh_ts)
    assert src_hb == "har_blend"
    assert sig_hb == pytest.approx(0.75 * 10.0 + 0.25 * 16.0)

    # 3. BTC 4h config validation, anti-chase cb_prem_z / ret_5m vetoes, and UTC skip hours
    p4h = load_params(RESEARCH_DIR / "btc_4h_apex_alpha_paper.json")
    ap4h = ApexAlphaParams(**(p4h.apex_alpha or {}))
    assert ap4h.vol_mode == "dvol_heavy"
    assert ap4h.skip_utc_hours == (0, 20, 21)

    t_20 = 1_765_224_000 * NS_PER_SEC  # 2025-12-08 20:00:00 UTC (in skip_utc_hours)
    sm4h_skip = ApexAlphaStateMachine("cid-4h-20", t_20, t_20 + 14400 * NS_PER_SEC, ap4h)
    sm4h_skip.set_spot_open(100_000.0)
    sm4h_skip.on_spot_tick(101_000.0, t_20 + 8000 * NS_PER_SEC)
    assert sm4h_skip.on_book_update(t_20 + 8000 * NS_PER_SEC, b0_up, b0_dn) == []
    assert sm4h_skip.blocked_by_reason.get("skip_utc_hour", 0) >= 1

    # Fresh cb_prem_z chase veto & ret_5m exhaustion veto on 4h active hour (12:00 UTC)
    t_12 = 1_765_195_200 * NS_PER_SEC
    sm4h = ApexAlphaStateMachine("cid-4h-12", t_12, t_12 + 14400 * NS_PER_SEC, ap4h)
    sm4h.set_spot_open(100_000.0)
    sm4h.on_spot_tick(101_200.0, t_12 + 8000 * NS_PER_SEC)
    sm4h.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_12 + 8000 * NS_PER_SEC,
            binance_ts_ns=t_12 + 8000 * NS_PER_SEC,
            dvol_ts_ns=t_12 + 8000 * NS_PER_SEC,
            coinbase_ts_ns=t_12 + 8000 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
            spot_ofi_15m=0.01,
            cb_prem_z_4h=2.5,  # > 1.2 -> chase_cb_prem_z
            btc_ret_5m_bps=10.0,
        )
    )
    fav_up1 = BookTop(bid=0.74, ask=0.75, bid_size=50.0, ask_size=50.0)
    fav_dn1 = BookTop(bid=0.25, ask=0.26, bid_size=50.0, ask_size=50.0)
    assert sm4h.on_book_update(t_12 + 8000 * NS_PER_SEC, fav_up1, fav_dn1) == []
    fav_up2 = BookTop(bid=0.75, ask=0.76, bid_size=50.0, ask_size=50.0)
    fav_dn2 = BookTop(bid=0.24, ask=0.25, bid_size=50.0, ask_size=50.0)
    assert sm4h.on_book_update(t_12 + 8001 * NS_PER_SEC, fav_up2, fav_dn2) == []
    assert sm4h.blocked_by_reason.get("chase_cb_prem_z", 0) >= 1

    sm4h.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_12 + 8002 * NS_PER_SEC,
            binance_ts_ns=t_12 + 8002 * NS_PER_SEC,
            dvol_ts_ns=t_12 + 8002 * NS_PER_SEC,
            coinbase_ts_ns=t_12 + 8002 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
            spot_ofi_15m=0.01,
            cb_prem_z_4h=0.5,
            btc_ret_5m_bps=55.0,  # > 40.0 -> ret_5m_exhaustion
        )
    )
    sm4h.on_spot_tick(101_200.0, t_12 + 8002 * NS_PER_SEC)
    assert sm4h.on_book_update(t_12 + 8002 * NS_PER_SEC, fav_up2, fav_dn2) == []
    assert sm4h.blocked_by_reason.get("ret_5m_exhaustion", 0) >= 1


def test_apex_v2_twap60_anchor_and_runaway_trend_guard() -> None:
    """Verify V2 locks spot_open to 60s TWAP[-60s, 0s] and blocks runaway ER/VR trends."""
    ws = 1_765_200_000 * NS_PER_SEC
    we = ws + 900 * NS_PER_SEC
    p = ApexAlphaParams(
        sleeve_mode="convex_dislocation",
        interval_mins=15,
        twap_open_sec=60.0,
        vol_mult=1.0,
        entry_start_sec=120.0,
        entry_cutoff_sec=120.0,
        min_impulse_bps=3.5,
        pure_dislocation_ev=0.0,
        max_entries_per_window=1,
        max_vr_5m=1.45,
        max_er_30m=0.45,
    )
    tracker = HarMr1hTracker()
    # Seed 40 monotonic trending 1m bars -> high ER (~1.0) & high VR (> 1.45)
    start_ms = ws // NS_PER_MS
    bars = [
        Closed1mBar(
            open_ms=start_ms - (40 - i) * MS_PER_MIN,
            open=49_000.0 + i * 10.0,
            high=49_000.0 + (i + 1) * 10.0,
            low=49_000.0 + i * 10.0,
            close=49_000.0 + (i + 1) * 10.0,
        )
        for i in range(40)
    ]
    tracker.seed_closed_1m_bars(bars, now_ns=ws)

    sm = ApexAlphaStateMachine("cid-v2-twap", ws, we, p, har_tracker=tracker)
    # Feed pre-open ticks at 49,400 over [-60s, -2s] and a 1s wick at 49,350 at t=0
    for sec in (-55, -40, -25, -10):
        sm.on_spot_tick(49_400.0, ws + sec * NS_PER_SEC)
    sm.on_spot_tick(49_350.0, ws)
    # TWAP[-60s, 0s] should stay very close to 49,400 (NOT single-tick wick 49,350)
    assert sm.spot_open is not None
    assert sm.spot_open > 49_390.0

    # At t=130s, even with snapback impulse, monotonic trend must be blocked by VR/ER guard
    t_entry = ws + 130 * NS_PER_SEC
    sm.on_spot_tick(49_300.0, t_entry - 12 * NS_PER_SEC)
    sm.on_spot_tick(49_340.0, t_entry)
    b1_up = BookTop(bid=0.28, ask=0.30, bid_size=50.0, ask_size=50.0)
    b1_dn = BookTop(bid=0.70, ask=0.72, bid_size=50.0, ask_size=50.0)
    b2_up = BookTop(bid=0.29, ask=0.31, bid_size=50.0, ask_size=50.0)
    b2_dn = BookTop(bid=0.69, ask=0.71, bid_size=50.0, ask_size=50.0)
    sm.on_book_update(t_entry - NS_PER_SEC, b1_up, b1_dn)
    acts = sm.on_book_update(t_entry, b2_up, b2_dn)
    assert acts == []
    assert (
        sm.blocked_by_reason.get("vr_breakout_regime", 0)
        + sm.blocked_by_reason.get("er_runaway_trend", 0)
    ) >= 1


def test_apex_alpha_integrated_into_poly_strategy_base_and_unified_live_manifest() -> None:
    """Verify ApexAlpha uses PolyStrategyBase declaratives and runs as Shadow in main manifest."""
    from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy

    assert ApexAlphaStrategy.PARAM_BLOCK_ATTR == "apex_alpha"
    assert ApexAlphaStrategy.REQUIRE_HAR_MR_TRACKER is True

    manifest = load_service_manifest(RESEARCH_DIR / "live_service_btc_hybrid_1h_har.json")
    rt = build_multi_strategy_runtime(manifest, dry_run=True, tg_enabled=False)
    try:
        by_id = {str(s.strategy_id): s for s in rt.slots}
        for sid, iv in (
            ("POLY-PAPER-APEX15M", 15),
            ("POLY-PAPER-APEX1H", 60),
            ("POLY-PAPER-APEX4H", 240),
        ):
            slot = by_id[sid]
            assert slot.mode == "paper"
            assert slot.params.strategy_type == "apex_alpha"
            assert slot.params.interval_mins == iv
            assert isinstance(slot.strategy, ShadowPaperBuyOnlyMMStrategy)
            assert isinstance(slot.strategy, ApexAlphaStrategy)
            assert slot.strategy._har_mr_tracker is not None
        sm15 = by_id["POLY-PAPER-APEX15M"].strategy._build_window_state_machine(
            condition_id="cid-shadow-15m",
            window_start_ns=T0_NS,
            window_end_ns=T0_NS + 900 * NS_PER_SEC,
        )
        assert isinstance(sm15, ApexAlphaStateMachine)
        assert sm15.params.twap_open_sec == pytest.approx(60.0)
        assert sm15.params.max_entries_per_window == 1
        assert sm15.params.pure_dislocation_ev == pytest.approx(0.0)
        assert sm15.params.max_vr_5m == pytest.approx(1.45)
        assert sm15.params.max_er_30m == pytest.approx(0.45)
    finally:
        rt.close()



