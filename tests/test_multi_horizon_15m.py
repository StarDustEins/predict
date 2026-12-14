"""Comprehensive unit, protocol, and BacktestEngine tests for MultiHorizon15m."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from nautilus_trader.adapters.polymarket import POLYMARKET_VENUE
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import LoggerConfig
from nautilus_trader.execution import (
    MakerTakerFeeModel,
    ProbabilityPriceFeeModel,
    StaticLatencyModel,
)
from nautilus_trader.live.config import resolve_path
from nautilus_trader.model import (
    AccountType,
    BookType,
    Currency,
    Money,
    OmsType,
    OrderSide,
    StrategyId,
    TraderId,
)
from pydantic import ValidationError

from poly_mm.backtest import (
    BINANCE_VENUE,
    NS_PER_MS,
    NS_PER_SEC,
    _make_binary_option,
    _make_spot_instrument,
    _poly_quote,
    _spot_quote,
)
from poly_mm.config import BuyOnlyMMConfig, StrategyParams, load_params
from poly_mm.cross_asset import CrossAssetConfirmMonitor
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.intel import MarketIntelSnapshot, student_t_cdf_df12
from poly_mm.multi_horizon_15m import MultiHorizon15mParams, MultiHorizon15mStateMachine
from poly_mm.pricing import compute_ev_capped_taker_limit, effective_taker_price
from poly_mm.service import ServiceManifest
from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy
from poly_mm.strategies import (
    MultiHorizon15mStrategy,
    PaperMultiHorizon15mStrategy,
    default_registry,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESEARCH_CONFIG_DIR = REPO_ROOT / "config" / "research"

# 2026-12-10 12:00:00 UTC (exact hour and 15m boundary)
BASE_START_SEC = 1_796_904_000
BASE_START_NS = BASE_START_SEC * NS_PER_SEC
BASE_END_NS = BASE_START_NS + 900 * NS_PER_SEC


def _make_har_tracker(
    *,
    n_bars: int = 80,
    start_ns: int = BASE_START_NS,
    base_px: float = 100_000.0,
) -> HarMr1hTracker:
    tracker = HarMr1hTracker()
    start_ms = start_ns // NS_PER_MS
    bars: list[Closed1mBar] = []
    px = base_px
    for idx in range(n_bars, 0, -1):
        open_ms = start_ms - idx * 60_000
        step = 15.0 if idx % 2 == 0 else -12.0
        o = px
        c = px + step
        h = max(o, c) + 8.0
        low = min(o, c) - 8.0
        bars.append(Closed1mBar(open_ms=open_ms, open=o, high=h, low=low, close=c))
        px = c
    tracker.seed_closed_1m_bars(bars, now_ns=start_ns)
    return tracker


def _make_sm(
    *,
    max_entries: int = 1,
    vol_mode: str = "rv60_dvol_65_35",
    har_tracker: HarMr1hTracker | None = None,
    cross_asset_monitor: CrossAssetConfirmMonitor | None = None,
    twap_open_sec: float = 0.0,
    **overrides: object,
) -> MultiHorizon15mStateMachine:
    params = MultiHorizon15mParams(
        max_entries_per_window=max_entries,
        vol_mode=vol_mode,  # type: ignore[arg-type]
        twap_open_sec=twap_open_sec,
        **overrides,  # type: ignore[arg-type]
    )
    return MultiHorizon15mStateMachine(
        condition_id="cond-mh-test",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_END_NS,
        params=params,
        har_tracker=har_tracker,
        cross_asset_monitor=cross_asset_monitor,
    )


def _prime_book(sm: MultiHorizon15mStateMachine, t0_sec: int = 10) -> None:
    """Send initial book quote inside window so min_book_updates_before_entry >= 2 passes."""
    sm.on_book_update(
        BASE_START_NS + t0_sec * NS_PER_SEC,
        BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0),
    )


# ======================================================================
# 1. Schema Validation
# ======================================================================


def test_params_validation_rejects_invalid_fields_and_bounds() -> None:
    p = MultiHorizon15mParams()
    assert p.interval_mins == 15
    assert p.entry_min_price == pytest.approx(0.45)
    assert p.entry_max_price == pytest.approx(0.84)

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(interval_mins=5)

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(unknown_param=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(entry_min_price=0.10)

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(entry_min_price=0.70, entry_max_price=0.70)

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(entry_max_price=0.95)

    with pytest.raises(ValidationError):
        MultiHorizon15mParams(entry_start_sec=800.0, entry_cutoff_sec=120.0)


# ======================================================================
# 2. Blended Volatility, Student-t(12) Fair Value & Multi-Horizon Tilts
# ======================================================================


def test_blended_volatility_fallback_chain_and_student_t12_fair_prob() -> None:
    tracker = _make_har_tracker(n_bars=80)
    sm = _make_sm(har_tracker=tracker)
    ts_ns = BASE_START_NS + 60 * NS_PER_SEC

    # 1. Both RV60 and DVOL fresh -> 0.65 * rv60 + 0.35 * dvol
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=ts_ns,
            binance_ts_ns=ts_ns - 5 * NS_PER_SEC,
            dvol_ts_ns=ts_ns - 5 * NS_PER_SEC,
            spot_rv_60m_bps=10.0,
            dvol_1m_bps=20.0,
        )
    )
    sig_blend, src_blend = sm._compute_sigma_1m_bps(ts_ns)
    assert src_blend == "rv60_dvol_65_35"
    assert sig_blend == pytest.approx(0.65 * 10.0 + 0.35 * 20.0)

    # 2. DVOL stale -> RV60 only
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=ts_ns,
            binance_ts_ns=ts_ns - 5 * NS_PER_SEC,
            dvol_ts_ns=ts_ns - 300 * NS_PER_SEC,
            spot_rv_60m_bps=12.5,
            dvol_1m_bps=25.0,
        )
    )
    sig_rv, src_rv = sm._compute_sigma_1m_bps(ts_ns)
    assert src_rv == "rv60"
    assert sig_rv == pytest.approx(12.5)

    # 3. Both stale -> HarMr1hTracker fallback
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=ts_ns,
            binance_ts_ns=ts_ns - 300 * NS_PER_SEC,
            dvol_ts_ns=ts_ns - 300 * NS_PER_SEC,
            spot_rv_60m_bps=12.5,
            dvol_1m_bps=25.0,
        )
    )
    sig_har, src_har = sm._compute_sigma_1m_bps(ts_ns)
    assert src_har == "har_fallback"
    assert 4.0 <= sig_har <= 45.0

    # 4. Empty tracker + no intel -> default_sigma_1m_bps
    sm_empty = _make_sm(default_sigma_1m_bps=9.5)
    sig_def, src_def = sm_empty._compute_sigma_1m_bps(ts_ns)
    assert src_def == "default"
    assert sig_def == pytest.approx(9.5)

    # 5. Student-t(12) fair prob verification
    sm_empty.set_spot_open(100_000.0, clean=True)
    fv = sm_empty._compute_fair_value(ts_ns, 100_080.0)
    tau_min = 14.0
    sigma_tau = (9.5 / 10_000.0) * (tau_min**0.5)
    import math

    z_expected = (math.log(100_080.0 / 100_000.0) - 0.5 * sigma_tau * sigma_tau) / sigma_tau
    assert fv.p_fair_up == pytest.approx(student_t_cdf_df12(z_expected), abs=1e-12)


def test_multi_horizon_tilts_bounded_and_fail_open() -> None:
    tracker = _make_har_tracker(n_bars=80, base_px=99_000.0)
    # Seed explicit exact hour open at BASE_START_NS
    hour_bar = Closed1mBar(
        open_ms=BASE_START_NS // NS_PER_MS,
        open=100_000.0,
        high=100_050.0,
        low=99_950.0,
        close=100_020.0,
    )
    tracker.seed_closed_1m_bars([hour_bar], now_ns=BASE_START_NS + 60 * NS_PER_SEC)

    ca = CrossAssetConfirmMonitor(lookback_sec=30.0, max_stale_ms=5000)
    t_eval_ns = BASE_START_NS + 90 * NS_PER_SEC
    t_eval_ms = t_eval_ns // NS_PER_MS
    ca.update_primary(100_000.0, t_eval_ms - 30_000)
    ca.update_primary(100_000.0, t_eval_ms - 1_000)
    ca.update_reference(2_000.0, t_eval_ms - 30_000)
    ca.update_reference(2_010.0, t_eval_ms - 1_000)  # +50 bps ETH lead

    sm = _make_sm(har_tracker=tracker, cross_asset_monitor=ca)
    sm.set_spot_open(100_000.0, clean=True)
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_eval_ns,
            binance_ts_ns=t_eval_ns - 2 * NS_PER_SEC,
            dvol_ts_ns=t_eval_ns - 2 * NS_PER_SEC,
            spot_rv_60m_bps=10.0,
            dvol_1m_bps=10.0,
            perp_spot_basis_bps=25.0,  # saturated +0.012
        )
    )
    # +50 bps spot vs 1h open -> saturated +0.010; +50 bps ETH lead -> saturated +0.012
    fv_max = sm._compute_fair_value(t_eval_ns, 100_500.0)
    assert fv_max.delta_p_up == pytest.approx(0.034, abs=1e-9)
    assert fv_max.p_model_up == pytest.approx(min(0.99, fv_max.p_fair_up + 0.034), abs=1e-9)

    # Stale cross_asset & stale intel fail-open to 0.0 for those components
    fv_stale = sm._compute_fair_value(t_eval_ns + 10 * 60 * NS_PER_SEC, 100_500.0)
    assert fv_stale.eth_lead_up_bps == pytest.approx(0.0)
    assert fv_stale.basis_bps == pytest.approx(0.0)
    assert fv_stale.delta_p_up == pytest.approx(0.010, abs=1e-9)  # only 1h spot remains


# ======================================================================
# 3. Book Hygiene & Stale / Frozen-Book Guards
# ======================================================================


def test_book_hygiene_and_frozen_book_guards() -> None:
    sm = _make_sm()
    sm.set_spot_open(100_000.0, clean=True)
    t1 = BASE_START_NS + 25 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t1)

    # 1. Fewer than 2 book updates -> stale_frozen_book
    acts = sm.on_book_update(
        t1,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.48, ask=0.50, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("stale_frozen_book", 0) == 1

    # 2. Stale > 20s without quote change -> stale_frozen_book
    t_stale = t1 + 22 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t_stale)
    acts = sm.on_book_update(
        t_stale,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.48, ask=0.50, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("stale_frozen_book", 0) == 2

    # 3. Wide spread > 0.045 -> wide_spread
    t_wide = t_stale + 2 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t_wide)
    acts = sm.on_book_update(
        t_wide,
        BookTop(bid=0.49, ask=0.55, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.44, ask=0.47, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("wide_spread", 0) == 1

    # 4. Bad complement ask sum (< 0.94 or > 1.08) -> complement_desync
    t_comp = t_wide + 2 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t_comp)
    acts = sm.on_book_update(
        t_comp,
        BookTop(bid=0.56, ask=0.58, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.52, ask=0.54, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("complement_desync", 0) == 1

    # 5. Thin L1 depth (0 < ask_size < min_order_shares) -> insufficient_l1_depth
    t_thin = t_comp + 2 * NS_PER_SEC
    sm.on_spot_tick(100_150.0, t_thin)
    acts = sm.on_book_update(
        t_thin,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=2.0),
        BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("insufficient_l1_depth", 0) == 1

    # 6. Dust ask (< 0.14) -> dust_ask
    t_dust = t_thin + 2 * NS_PER_SEC
    sm.on_spot_tick(99_600.0, t_dust)
    acts = sm.on_book_update(
        t_dust,
        BookTop(bid=0.08, ask=0.10, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.88, ask=0.90, bid_size=50.0, ask_size=50.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("dust_ask", 0) == 1


def test_repeated_identical_frozen_ticks_stay_blocked() -> None:
    """Identical repeated book quotes must NOT increment _book_update_count past 1."""
    sm = _make_sm()
    sm.set_spot_open(100_000.0, clean=True)
    frozen_up = BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0)
    frozen_dn = BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0)

    for sec in range(20, 60, 2):
        ts_ns = BASE_START_NS + sec * NS_PER_SEC
        sm.on_spot_tick(100_250.0, ts_ns)
        acts = sm.on_book_update(ts_ns, frozen_up, frozen_dn)
        assert acts == []

    assert sm._book_update_count == 1
    assert sm.blocked_by_reason.get("stale_frozen_book", 0) == 20


def test_1c_wobble_frozen_book_blocked_by_observed_ask_range() -> None:
    """Tiny 1c-2c wobbles (range < 0.03) stay blocked even across >=3 distinct tuples."""
    sm = _make_sm()
    sm.set_spot_open(100_000.0, clean=True)

    wobble_quotes = (
        (22, BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0),
         BookTop(bid=0.49, ask=0.51, bid_size=50.0, ask_size=50.0)),
        (26, BookTop(bid=0.49, ask=0.50, bid_size=50.0, ask_size=50.0),
         BookTop(bid=0.50, ask=0.51, bid_size=50.0, ask_size=50.0)),
        (30, BookTop(bid=0.48, ask=0.49, bid_size=50.0, ask_size=50.0),
         BookTop(bid=0.51, ask=0.52, bid_size=50.0, ask_size=50.0)),
        (34, BookTop(bid=0.49, ask=0.50, bid_size=50.0, ask_size=50.0),
         BookTop(bid=0.50, ask=0.51, bid_size=50.0, ask_size=50.0)),
    )
    for sec, bu, bd in wobble_quotes:
        ts_ns = BASE_START_NS + sec * NS_PER_SEC
        sm.on_spot_tick(100_200.0, ts_ns)
        acts = sm.on_book_update(ts_ns, bu, bd)
        assert acts == []

    assert sm._book_update_count == 4
    assert sm.get_metrics()["observed_ask_range"] == pytest.approx(0.02)
    assert sm.blocked_by_reason.get("stale_frozen_book", 0) == 4

    # Real >= 0.03 price movement unlocks entry
    t_real = BASE_START_NS + 38 * NS_PER_SEC
    sm.on_spot_tick(100_220.0, t_real)
    acts_ok = sm.on_book_update(
        t_real,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=50.0),
        BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=50.0),
    )
    assert len(acts_ok) == 1
    assert isinstance(acts_ok[0], PlaceTakerBuy)
    assert acts_ok[0].outcome == "Up"


# ======================================================================
# 4. Tranche-1, Dynamic EV Limit, FAK Backoff & Tranche-2 Dip Scaling
# ======================================================================


def test_tranche1_selection_ev_limit_and_fak_rejection_backoff() -> None:
    sm = _make_sm(max_entries=1)
    sm.set_spot_open(100_000.0, clean=True)
    _prime_book(sm, t0_sec=10)

    t1 = BASE_START_NS + 30 * NS_PER_SEC
    sm.on_spot_tick(100_120.0, t1)
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t1,
            binance_ts_ns=t1 - 2 * NS_PER_SEC,
            dvol_ts_ns=t1 - 2 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
        )
    )
    # Up fair prob >> 0.50, ask = 0.52 -> strong positive edge
    acts = sm.on_book_update(
        t1,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=30.0),
    )
    assert len(acts) == 1
    act = acts[0]
    assert isinstance(act, PlaceTakerBuy)
    assert act.outcome == "Up"
    assert act.intent == OrderIntent.BUILD
    assert 5.0 <= act.shares <= 30.0
    fv = sm._last_fv
    assert fv is not None
    raw_edge = fv.p_model_up - effective_taker_price(0.52, 0.05)
    exp_slip = min(0.03, 0.45 * raw_edge)
    exp_lim = compute_ev_capped_taker_limit(
        best_ask=0.52,
        fair_prob=fv.p_model_up,
        min_ev=0.03,
        slip_cap=exp_slip,
        max_price=0.94,
        taker_fee_theta=0.05,
    )
    assert act.max_price == pytest.approx(exp_lim)

    # Simulate FAK rejection -> exponential 250ms backoff
    sm.on_taker_submitted("CID-1", t1, shares=act.shares, intent=OrderIntent.BUILD)
    sm.on_order_rejected("CID-1", reason="no orders found to match FAK", ts_ns=t1 + 50 * NS_PER_MS)
    # Within 250ms backoff -> blocked
    acts_blk = sm.on_book_update(
        t1 + 150 * NS_PER_MS,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=30.0),
    )
    assert acts_blk == []
    assert sm.blocked_by_reason.get("fak_backoff", 0) >= 1

    # After 250ms backoff expires -> re-emits
    t2 = t1 + 350 * NS_PER_MS
    sm.on_spot_tick(100_120.0, t2)
    acts_retry = sm.on_book_update(
        t2,
        BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=30.0),
    )
    assert len(acts_retry) == 1
    assert isinstance(acts_retry[0], PlaceTakerBuy)

    # Second rejection -> 500ms backoff
    sm.on_taker_submitted("CID-2", t2, shares=acts_retry[0].shares, intent=OrderIntent.BUILD)
    sm.on_order_rejected("CID-2", reason="FAK no match", ts_ns=t2 + 10 * NS_PER_MS)
    assert sm._fak_rej_count == 2
    assert sm._fak_backoff_until_ns == (t2 + 10 * NS_PER_MS) + 500 * NS_PER_MS


def test_tranche2_dip_scaling_gates_and_execution() -> None:
    sm = _make_sm(max_entries=2)
    sm.set_spot_open(100_000.0, clean=True)
    _prime_book(sm, t0_sec=10)

    # Tranche 1 at t=30s on Up @ 0.60
    t1 = BASE_START_NS + 30 * NS_PER_SEC
    sm.on_spot_tick(100_180.0, t1)
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t1,
            binance_ts_ns=t1 - 2 * NS_PER_SEC,
            dvol_ts_ns=t1 - 2 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
        )
    )
    acts1 = sm.on_book_update(
        t1,
        BookTop(bid=0.58, ask=0.60, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.38, ask=0.40, bid_size=50.0, ask_size=30.0),
    )
    assert len(acts1) == 1
    assert isinstance(acts1[0], PlaceTakerBuy)
    sm.on_taker_submitted("CID-T1", t1, shares=acts1[0].shares, intent=OrderIntent.BUILD)
    sm.on_fill("Up", acts1[0].shares, 0.60, True, t1 + 100 * NS_PER_MS, client_order_id="CID-T1")
    assert sm.entries_count == 1

    # 1. Insufficient drop (0.50 > 0.60 - 0.14 = 0.46) -> blocked
    t_no_drop = BASE_START_NS + 60 * NS_PER_SEC
    sm.on_spot_tick(100_030.0, t_no_drop - 10 * NS_PER_SEC)
    sm.on_spot_tick(100_060.0, t_no_drop)
    acts = sm.on_book_update(
        t_no_drop,
        BookTop(bid=0.48, ask=0.50, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.48, ask=0.50, bid_size=50.0, ask_size=30.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("scale_drop_insufficient", 0) == 1

    # 2. Sufficient drop (ask=0.44 <= 0.46) BUT weak 10s impulse (< 1.5 bps) -> blocked
    t_weak_imp = BASE_START_NS + 80 * NS_PER_SEC
    sm.on_spot_tick(100_060.0, t_weak_imp - 10 * NS_PER_SEC)
    sm.on_spot_tick(100_065.0, t_weak_imp)  # +0.5 bps < 1.5 bps
    acts = sm.on_book_update(
        t_weak_imp,
        BookTop(bid=0.42, ask=0.44, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.54, ask=0.56, bid_size=50.0, ask_size=30.0),
    )
    assert acts == []
    assert sm.blocked_by_reason.get("scale_impulse_insufficient", 0) == 1

    # 3. Strong 10s snap-back impulse (>= 1.5 bps) + ask=0.44 + un-tilted EV >= 0.07 -> Tranche 2!
    t_scale = BASE_START_NS + 100 * NS_PER_SEC
    sm.on_spot_tick(100_060.0, t_scale - 10 * NS_PER_SEC)
    sm.on_spot_tick(100_090.0, t_scale)  # +3.0 bps >= 1.5 bps
    acts2 = sm.on_book_update(
        t_scale,
        BookTop(bid=0.42, ask=0.44, bid_size=50.0, ask_size=25.0),
        BookTop(bid=0.54, ask=0.56, bid_size=50.0, ask_size=25.0),
    )
    assert len(acts2) == 1
    assert isinstance(acts2[0], PlaceTakerBuy)
    assert acts2[0].outcome == "Up"
    assert acts2[0].intent == OrderIntent.BUILD
    assert sm.last_entry_reason == "tranche_2"


# ======================================================================
# 5. Calibrated Kelly Sizing & Dirty Anchor Rejection
# ======================================================================


def test_calibrated_kelly_scales_with_equity_and_respects_cppi_and_depth() -> None:
    def _run_with_bankroll(eq: float, free: float, peak: float, ask_size: float) -> float:
        sm = _make_sm()
        sm.set_spot_open(100_000.0, clean=True)
        sm.set_unfrozen_sizing(
            SimpleNamespace(
                clip_shares=5.0,
                max_net_shares=10.0,
                equity_usdc=eq,
                free_usdc=free,
                peak_equity_usdc=peak,
                reason="test",
            )
        )
        _prime_book(sm, t0_sec=10)
        t1 = BASE_START_NS + 30 * NS_PER_SEC
        sm.on_spot_tick(100_120.0, t1)
        sm.set_intel_snapshot(
            MarketIntelSnapshot(
                ts_ns=t1,
                binance_ts_ns=t1 - 2 * NS_PER_SEC,
                dvol_ts_ns=t1 - 2 * NS_PER_SEC,
                spot_rv_60m_bps=8.0,
                dvol_1m_bps=8.0,
            )
        )
        acts = sm.on_book_update(
            t1,
            BookTop(bid=0.50, ask=0.52, bid_size=50.0, ask_size=ask_size),
            BookTop(bid=0.46, ask=0.48, bid_size=50.0, ask_size=50.0),
        )
        assert len(acts) == 1 and isinstance(acts[0], PlaceTakerBuy)
        return acts[0].shares

    sh_100 = _run_with_bankroll(100.0, 100.0, 100.0, 100.0)
    sh_300 = _run_with_bankroll(300.0, 300.0, 300.0, 100.0)
    sh_dd = _run_with_bankroll(150.0, 150.0, 220.0, 100.0)  # ~31.8% drawdown -> CPPI brake
    sh_depth = _run_with_bankroll(300.0, 300.0, 300.0, 12.0)

    assert sh_300 > sh_100
    assert sh_300 <= 40.0
    assert sh_dd < _run_with_bankroll(150.0, 150.0, 150.0, 100.0)
    assert sh_depth == pytest.approx(12.0)


def test_dirty_mid_window_spot_anchor_rejected_and_tracker_fallback_used() -> None:
    # 1. Direct state machine rejects clean=False
    sm = _make_sm()
    sm.set_spot_open(99_999.0, clean=False)
    assert sm.spot_open is None

    # 2. Strategy enforces ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK = False
    assert MultiHorizon15mStrategy.ALLOW_MID_WINDOW_SPOT_ANCHOR_FALLBACK is False
    tracker = _make_har_tracker(n_bars=10)
    open_bar = Closed1mBar(
        open_ms=BASE_START_NS // NS_PER_MS,
        open=100_250.0,
        high=100_300.0,
        low=100_200.0,
        close=100_280.0,
    )
    tracker.seed_closed_1m_bars([open_bar], now_ns=BASE_START_NS + 90 * NS_PER_SEC)
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=_make_spot_instrument("BTC").id,
        params=StrategyParams(symbol="BTC", interval_mins=15, strategy_type="multi_horizon_15m"),
        har_mr_tracker=tracker,
        strategy_id=StrategyId("TEST-MH-NO-DIRTY"),
    )
    strat = MultiHorizon15mStrategy(cfg)
    strat._last_spot_mid = 101_000.0
    strat._monotonic_ts_ns = BASE_START_NS + 120 * NS_PER_SEC
    up_inst = _make_binary_option(
        "cond-mh-clean", "UP", "Up", BASE_START_NS, BASE_END_NS, interval_mins=15
    )
    dn_inst = _make_binary_option(
        "cond-mh-clean", "DN", "Down", BASE_START_NS, BASE_END_NS, interval_mins=15
    )
    strat.subscribe_quotes = lambda _inst_id: None  # type: ignore[method-assign]
    ctx = strat._register_window(
        "cond-mh-clean", up_inst.id, dn_inst.id, BASE_START_NS, BASE_END_NS
    )
    assert isinstance(ctx.sm, MultiHorizon15mStateMachine)
    assert ctx.sm.spot_open == pytest.approx(100_250.0)


# ======================================================================
# 6. Protocol Compliance, Configs & BacktestEngine Smoke Test
# ======================================================================


def test_protocol_compliance_and_research_configs() -> None:
    registry = default_registry()
    report = registry.validate_protocols("multi_horizon_15m")
    assert report.is_nautilus_strategy is True
    assert report.conforms_all is True
    assert report.shadow_conforms_all is True
    assert report.missing_members == ()

    p1 = load_params(RESEARCH_CONFIG_DIR / "btc_15m_multi_horizon_paper.json")
    p2 = load_params(RESEARCH_CONFIG_DIR / "btc_15m_multi_horizon_scale2_paper.json")
    assert p1.strategy_type == "multi_horizon_15m"
    assert p1.interval_mins == 15
    assert p1.cross_asset_enabled is True
    assert p1.cross_asset_symbol == "ETH"
    assert p1.cross_asset_lookback_sec == pytest.approx(30.0)
    assert p1.multi_horizon_15m is not None
    assert p1.multi_horizon_15m["max_entries_per_window"] == 1
    assert p2.multi_horizon_15m is not None
    assert p2.multi_horizon_15m["max_entries_per_window"] == 2

    manifest = ServiceManifest.model_validate_json(
        (RESEARCH_CONFIG_DIR / "paper_service_multi_horizon_15m.json").read_text(encoding="utf-8")
    )
    assert manifest.mode == "paper"
    assert manifest.base_latency_ms == 400
    assert manifest.cancel_latency_ms == 550
    assert manifest.market_intel.enabled is True
    assert [s.id for s in manifest.strategies] == ["POLY-PAPER-MH15M", "POLY-PAPER-MH15M-SC2"]

    imp = registry.build_importable_config(p1, strategy_id="IMP-MH15M-01")
    assert resolve_path(imp.strategy_path) is MultiHorizon15mStrategy
    assert resolve_path(imp.config_path) is BuyOnlyMMConfig
    assert issubclass(PaperMultiHorizon15mStrategy, MultiHorizon15mStrategy)


def test_backtest_engine_smoke_multi_horizon_15m() -> None:
    params = load_params(RESEARCH_CONFIG_DIR / "btc_15m_multi_horizon_paper.json")
    cond_id = "cond-mh-smoke"

    spot_inst = _make_spot_instrument("BTC")
    eth_inst = _make_spot_instrument("ETH")
    up_inst = _make_binary_option(
        cond_id, "UP", "Up", BASE_START_NS, BASE_END_NS, interval_mins=15
    )
    dn_inst = _make_binary_option(
        cond_id, "DN", "Down", BASE_START_NS, BASE_END_NS, interval_mins=15
    )

    usdc = Currency.from_str("USDC")
    usdt = Currency.from_str("USDT")
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id=TraderId("BT-MH-15M-001"),
            logging=LoggerConfig(bypass_logging=True),
        )
    )
    engine.add_venue(
        venue=BINANCE_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(100_000.0, usdt)],
        fee_model=MakerTakerFeeModel(Decimal("0"), Decimal("0")),
        book_type=BookType.L1_MBP,
    )
    engine.add_venue(
        venue=POLYMARKET_VENUE,
        oms_type=OmsType.NETTING,
        account_type=AccountType.CASH,
        starting_balances=[Money(50_000.0, usdc)],
        fee_model=ProbabilityPriceFeeModel(
            maker_rate=Decimal("0"),
            taker_rate=Decimal(str(params.taker_fee_theta)),
        ),
        latency_model=StaticLatencyModel(
            base_latency_nanos=20 * NS_PER_MS,
            insert_latency_nanos=0,
            update_latency_nanos=0,
            cancel_latency_nanos=50 * NS_PER_MS,
        ),
        book_type=BookType.L1_MBP,
    )
    engine.add_instrument(spot_inst)
    engine.add_instrument(eth_inst)
    engine.add_instrument(up_inst)
    engine.add_instrument(dn_inst)

    har_tracker = _make_har_tracker(n_bars=80)
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=spot_inst.id,
        cross_asset_instrument_id=eth_inst.id,
        up_instrument_id=up_inst.id,
        down_instrument_id=dn_inst.id,
        condition_id=cond_id,
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_END_NS,
        params=params,
        har_mr_tracker=har_tracker,
        strategy_id=StrategyId("MH-15M-SMOKE-001"),
    )
    strategy = MultiHorizon15mStrategy(cfg)
    assert strategy.use_binance_feed is True
    engine.add_strategy(strategy)

    ticks = []
    for sec in range(-45, 901):
        ts_ns = BASE_START_NS + sec * NS_PER_SEC
        btc_px = 100_000.0 if sec < 0 else 100_000.0 + min(250.0, sec * 4.0)
        eth_px = 2_000.0 if sec < 0 else 2_000.0 + min(8.0, sec * 0.15)
        ticks.append(_spot_quote(spot_inst.id, btc_px, ts_ns))
        ticks.append(_spot_quote(eth_inst.id, eth_px, ts_ns + 500_000))
        if sec >= 0:
            # Keep Up ask mispriced in [0.51, 0.54] while BTC rallies +25 bps
            u_ask = 0.54 if sec < 15 else (0.51 if sec % 2 == 0 else 0.52)
            d_ask = 0.46 if sec < 15 else (0.49 if sec % 2 == 0 else 0.48)
            ticks.append(_poly_quote(up_inst.id, round(u_ask - 0.02, 2), u_ask, ts_ns + 1_000_000))
            ticks.append(_poly_quote(dn_inst.id, round(d_ask - 0.02, 2), d_ask, ts_ns + 2_000_000))

    engine.add_data(ticks, sort=True)
    engine.run()

    assert cond_id in strategy._windows
    assert isinstance(strategy._windows[cond_id].sm, MultiHorizon15mStateMachine)
    orders = engine.cache.orders()
    assert len(orders) > 0
    assert all(order.side == OrderSide.BUY for order in orders)
    assert any(order.filled_qty.as_double() > 0.0 for order in orders)


def test_v2_early_fav_cap_blocks_before_cutoff_and_allows_after_cutoff() -> None:
    sm = _make_sm(
        early_fav_cutoff_sec=180.0,
        early_fav_max_price=0.65,
    )
    sm.set_spot_open(100_000.0, clean=True)
    _prime_book(sm, t0_sec=10)

    # Strong rally so Up fair prob ~0.92; Up ask=0.70 has big EV (>0.15)
    t_early = BASE_START_NS + 60 * NS_PER_SEC
    sm.on_spot_tick(100_450.0, t_early)
    sm.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_early,
            binance_ts_ns=t_early - 2 * NS_PER_SEC,
            dvol_ts_ns=t_early - 2 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
        )
    )
    # Before 180s: ask=0.70 > 0.65 must be blocked with early_fav_cap
    acts_early = sm.on_book_update(
        t_early,
        BookTop(bid=0.68, ask=0.70, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.28, ask=0.30, bid_size=50.0, ask_size=30.0),
    )
    assert acts_early == []
    assert sm.blocked_by_reason.get("early_fav_cap", 0) == 1

    # Before 180s: ask=0.64 <= 0.65 IS allowed
    t_early_ok = BASE_START_NS + 70 * NS_PER_SEC
    sm.on_spot_tick(100_450.0, t_early_ok)
    acts_ok = sm.on_book_update(
        t_early_ok,
        BookTop(bid=0.62, ask=0.64, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.34, ask=0.36, bid_size=50.0, ask_size=30.0),
    )
    assert len(acts_ok) == 1
    assert isinstance(acts_ok[0], PlaceTakerBuy)
    assert acts_ok[0].outcome == "Up"

    # Fresh SM after 180s: ask=0.70 > 0.65 IS allowed once t_rel >= 180s
    sm2 = _make_sm(
        early_fav_cutoff_sec=180.0,
        early_fav_max_price=0.65,
    )
    sm2.set_spot_open(100_000.0, clean=True)
    _prime_book(sm2, t0_sec=165)
    t_late = BASE_START_NS + 185 * NS_PER_SEC
    sm2.on_spot_tick(100_450.0, t_late)
    sm2.set_intel_snapshot(
        MarketIntelSnapshot(
            ts_ns=t_late,
            binance_ts_ns=t_late - 2 * NS_PER_SEC,
            dvol_ts_ns=t_late - 2 * NS_PER_SEC,
            spot_rv_60m_bps=8.0,
            dvol_1m_bps=8.0,
        )
    )
    acts_late = sm2.on_book_update(
        t_late,
        BookTop(bid=0.68, ask=0.70, bid_size=50.0, ask_size=30.0),
        BookTop(bid=0.28, ask=0.30, bid_size=50.0, ask_size=30.0),
    )
    assert len(acts_late) == 1
    assert isinstance(acts_late[0], PlaceTakerBuy)
    assert acts_late[0].outcome == "Up"


def test_v2_json_configs_load_cleanly() -> None:
    p_v2 = load_params(RESEARCH_CONFIG_DIR / "btc_15m_multi_horizon_v2_paper.json")
    p_v2_sc2 = load_params(RESEARCH_CONFIG_DIR / "btc_15m_multi_horizon_v2_scale2_paper.json")
    assert p_v2.strategy_type == "multi_horizon_15m"
    assert p_v2.multi_horizon_15m is not None
    mp1 = MultiHorizon15mParams(**p_v2.multi_horizon_15m)
    assert mp1.early_fav_cutoff_sec == pytest.approx(180.0)
    assert mp1.early_fav_max_price == pytest.approx(0.65)
    assert mp1.max_entries_per_window == 1

    assert p_v2_sc2.multi_horizon_15m is not None
    mp2 = MultiHorizon15mParams(**p_v2_sc2.multi_horizon_15m)
    assert mp2.early_fav_cutoff_sec == pytest.approx(180.0)
    assert mp2.early_fav_max_price == pytest.approx(0.65)
    assert mp2.max_entries_per_window == 2
    assert mp2.scale_min_drop == pytest.approx(0.16)
