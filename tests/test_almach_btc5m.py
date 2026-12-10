"""Unit and integration tests for the optimized Almach BTC 5m dual-mode strategy."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm.almach_btc5m import (
    AlmachBtc5mParams,
    AlmachBtc5mRegimeTracker,
    AlmachBtc5mStateMachine,
)
from poly_mm.config import BuyOnlyMMConfig, load_params
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import SpotTwapTracker
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    RequestMerge,
)
from poly_mm.strategies import AlmachBtc5mStrategy, default_registry

REPO_ROOT = Path(__file__).resolve().parent.parent
NS_PER_SEC = 1_000_000_000
# 2026-12-07T10:00:00Z (non-Late-US hour)
WS_NORMAL_NS = 1_796_637_600 * NS_PER_SEC
WE_NORMAL_NS = WS_NORMAL_NS + 300 * NS_PER_SEC
# 2026-12-07T22:00:00Z (Late US 21-24 UTC)
WS_LATE_US_NS = 1_796_680_800 * NS_PER_SEC
WE_LATE_US_NS = WS_LATE_US_NS + 300 * NS_PER_SEC


class _FixedVol:
    def __init__(self, sigma_1m_bps: float = 15.0) -> None:
        self._sigma_1m_bps = sigma_1m_bps

    @property
    def sigma_1s(self) -> float:
        return (self._sigma_1m_bps / 10_000.0) / (60.0**0.5)

    @property
    def sigma_1m_bps(self) -> float:
        return self._sigma_1m_bps

    def update(self, price: float, ts_ms: int) -> float:
        _ = (price, ts_ms)
        return self.sigma_1s


def _make_sm(
    *,
    ws_ns: int = WS_NORMAL_NS,
    we_ns: int = WE_NORMAL_NS,
    sigma_1m_bps: float = 15.0,
    regime_tracker: AlmachBtc5mRegimeTracker | None = None,
    **param_overrides: object,
) -> AlmachBtc5mStateMachine:
    params = AlmachBtc5mParams(**param_overrides)
    twap = SpotTwapTracker(window_sec=120.0)
    return AlmachBtc5mStateMachine(
        condition_id="cid-almach-test",
        window_start_ns=ws_ns,
        window_end_ns=we_ns,
        params=params,
        vol_estimator=_FixedVol(sigma_1m_bps),
        twap_tracker=twap,
        regime_tracker=regime_tracker,
    )


def test_almach_btc5m_full_contract() -> None:
    """Scan strategy.py and paper.py for all `sm.<attr>` usages: assert 0 missing."""
    attrs: set[str] = set()
    for rel in ("src/poly_mm/strategy.py", "src/poly_mm/paper.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        attrs.update(re.findall(r"\bsm\.([a-zA-Z_][a-zA-Z0-9_]*)", text))
    assert len(attrs) >= 40
    sm = _make_sm()
    missing = sorted(a for a in attrs if not hasattr(sm, a))
    assert missing == [], f"Missing WindowStateMachine contract attributes: {missing}"


def test_mode_a_guards_open_cliff_toxic_mid_and_late_trap() -> None:
    sm = _make_sm()
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_250.0, WS_NORMAL_NS + 5 * NS_PER_SEC)

    book_86 = (BookTop(0.86, 0.87, 100, 100), BookTop(0.13, 0.14, 100, 100))
    # Blocked inside 0..12s open toxicity cliff
    assert sm.decide(WS_NORMAL_NS + 5 * NS_PER_SEC, *book_86) == []
    assert sm.blocked_by_reason.get("early_open_toxicity_guard", 0) >= 1

    # Toxic [0.68, 0.80) mid-band is strictly banned in Mode A
    sm.on_spot_tick(100_120.0, WS_NORMAL_NS + 60 * NS_PER_SEC)
    book_74 = (BookTop(0.74, 0.75, 100, 100), BookTop(0.25, 0.26, 100, 100))
    assert sm.decide(WS_NORMAL_NS + 60 * NS_PER_SEC, *book_74) == []
    assert sm.blocked_by_reason.get("price_out_of_band", 0) >= 1

    # Mode A quotes Post-Only Maker in [0.80, 0.98] when TWAP-BS edge >= -0.005
    sm.on_spot_tick(100_400.0, WS_NORMAL_NS + 90 * NS_PER_SEC)
    acts = sm.decide(WS_NORMAL_NS + 90 * NS_PER_SEC, *book_86)
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Up"
    assert acts[0].price == pytest.approx(0.86)
    assert acts[0].size == pytest.approx(5.0)
    assert acts[0].intent == OrderIntent.BUILD

    # Late [0.80, 0.85) x [270s, 300s] trap is strictly blocked
    sm_late = _make_sm()
    sm_late.set_spot_open(100_000.0)
    sm_late.on_spot_tick(100_080.0, WS_NORMAL_NS + 280 * NS_PER_SEC)
    book_82 = (BookTop(0.82, 0.83, 100, 100), BookTop(0.17, 0.18, 100, 100))
    assert sm_late.decide(WS_NORMAL_NS + 280 * NS_PER_SEC, *book_82) == []
    assert sm_late.blocked_by_reason.get("price_out_of_band", 0) >= 1


def test_mode_a_allows_add_higher_above_080_and_enforces_sl_safe_risk_cap() -> None:
    sm = _make_sm(order_size=5.0, max_net_shares=20.0, max_window_risk_cost_usdc=10.0)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_500.0, WS_NORMAL_NS + 60 * NS_PER_SEC)

    book_85 = (BookTop(0.85, 0.86, 100, 100), BookTop(0.14, 0.15, 100, 100))
    a1 = sm.decide(WS_NORMAL_NS + 60 * NS_PER_SEC, *book_85)
    assert isinstance(a1[0], PlaceMakerBid)
    sm.on_order_acked("o1", "Up", 0.85, 5.0, OrderIntent.BUILD, WS_NORMAL_NS + 60 * NS_PER_SEC)
    sm.on_fill("Up", 5.0, 0.85, False, WS_NORMAL_NS + 62 * NS_PER_SEC, client_order_id="o1")

    # After 10s add cooldown, Mode A allows ADD_HIGHER at 0.90 (within $10 risk cap)
    sm.on_spot_tick(100_700.0, WS_NORMAL_NS + 75 * NS_PER_SEC)
    book_90 = (BookTop(0.90, 0.91, 100, 100), BookTop(0.09, 0.10, 100, 100))
    a2 = sm.decide(WS_NORMAL_NS + 75 * NS_PER_SEC, *book_90)
    assert len(a2) == 1
    assert isinstance(a2[0], PlaceMakerBid)
    assert a2[0].price == pytest.approx(0.90)
    sm.on_order_acked("o2", "Up", 0.90, 5.0, OrderIntent.BUILD, WS_NORMAL_NS + 75 * NS_PER_SEC)
    sm.on_fill("Up", 5.0, 0.90, False, WS_NORMAL_NS + 77 * NS_PER_SEC, client_order_id="o2")

    # Risk cost is now $8.75 -> 3rd clip at $0.92 ($4.60) exceeds $10 risk cap
    sm.on_spot_tick(100_800.0, WS_NORMAL_NS + 95 * NS_PER_SEC)
    book_92 = (BookTop(0.92, 0.93, 100, 100), BookTop(0.07, 0.08, 100, 100))
    assert sm.decide(WS_NORMAL_NS + 95 * NS_PER_SEC, *book_92) == []
    assert sm.blocked_by_reason.get("max_inventory_or_risk_cap", 0) >= 1


def test_two_stage_sl_soft_maker_to_hard_taker_and_max_one_flip() -> None:
    sm = _make_sm(order_size=5.0, max_net_shares=20.0, max_window_risk_cost_usdc=5.0)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_400.0, WS_NORMAL_NS + 60 * NS_PER_SEC)
    sm.on_fill("Up", 10.0, 0.85, False, WS_NORMAL_NS + 60 * NS_PER_SEC)
    assert sm.risk_increasing_cost_usdc == pytest.approx(8.5)  # Exceeds cap, yet SL must still fire

    # Stage 1 Soft-SL Maker: unrealized loss = 0.85 + 0.68 - 1.00 = 0.53 >= 0.21, bid=0.68
    # Note: keep hard_loss checked with ask=0.69 (< hard_sl_opp_price 0.70) so Soft-SL fires first
    sm.on_spot_tick(99_800.0, WS_NORMAL_NS + 120 * NS_PER_SEC)
    book_soft = (BookTop(0.31, 0.32, 100, 100), BookTop(0.68, 0.69, 100, 100))
    acts_soft = sm.decide(WS_NORMAL_NS + 120 * NS_PER_SEC, *book_soft)
    assert len(acts_soft) == 1
    assert isinstance(acts_soft[0], PlaceMakerBid)
    assert acts_soft[0].outcome == "Down"
    assert acts_soft[0].intent == OrderIntent.SOFT_SL
    assert acts_soft[0].size == pytest.approx(5.0)  # 50% gradual trim

    # Stage 2 Hard-SL Capped Taker: ask=0.75, loss=0.60 >= 0.31, adverse spot velocity confirmed
    sm.on_order_acked(
        "sl1", "Down", 0.68, 5.0, OrderIntent.SOFT_SL, WS_NORMAL_NS + 120 * NS_PER_SEC
    )
    sm.on_spot_tick(99_600.0, WS_NORMAL_NS + 130 * NS_PER_SEC)
    book_hard = (BookTop(0.24, 0.25, 100, 100), BookTop(0.74, 0.75, 100, 100))
    acts_hard = sm.decide(WS_NORMAL_NS + 130 * NS_PER_SEC, *book_hard)
    assert any(isinstance(a, CancelOrder) for a in acts_hard)
    taker_acts = [a for a in acts_hard if isinstance(a, PlaceTakerBuy)]
    assert len(taker_acts) == 1
    assert taker_acts[0].outcome == "Down"
    assert taker_acts[0].shares == pytest.approx(10.0)  # Decisive exact flatten to net=0
    assert taker_acts[0].max_price <= sm.params.hard_sl_max_taker_price
    assert taker_acts[0].intent == OrderIntent.HARD_SL

    # Fill Hard-SL -> triggers MERGE recycling and increments flips=1
    sm.on_fill(
        "Down",
        10.0,
        0.75,
        True,
        WS_NORMAL_NS + 131 * NS_PER_SEC,
        intent=OrderIntent.HARD_SL,
    )
    assert sm.flips == 1
    assert sm.sl_exits == 1
    merge_act = sm.check_merge(WS_NORMAL_NS + 131 * NS_PER_SEC)
    assert isinstance(merge_act, RequestMerge)
    assert merge_act.matched_shares == pytest.approx(10.0)


def test_mode_b_contrarian_entry_pair_arb_lock_and_no_add_higher() -> None:
    sm = _make_sm(regime_mode="mode_b", order_size=5.0, max_net_shares=15.0)
    sm.set_spot_open(100_000.0)
    # Spot slightly below open (Up is underdog with ~0.44 fair prob, book at 0.35 -> +9c edge!)
    sm.on_spot_tick(99_970.0, WS_NORMAL_NS + 40 * NS_PER_SEC)
    book_b = (BookTop(0.35, 0.36, 100, 100), BookTop(0.64, 0.65, 100, 100))
    acts = sm.decide(WS_NORMAL_NS + 40 * NS_PER_SEC, *book_b)
    assert len(acts) == 1
    assert isinstance(acts[0], PlaceMakerBid)
    assert acts[0].outcome == "Up"
    assert acts[0].price == pytest.approx(0.35)

    # Fill Leg 1 (5 sh Up @ 0.35)
    sm.on_order_acked("mb1", "Up", 0.35, 5.0, OrderIntent.BUILD, WS_NORMAL_NS + 40 * NS_PER_SEC)
    sm.on_fill("Up", 5.0, 0.35, False, WS_NORMAL_NS + 45 * NS_PER_SEC, client_order_id="mb1")

    # Now spot flips UP -> Down drops to 0.45 -> PairCost = 0.35 + 0.45 = 0.80 <= 0.92 -> Pair-Arb!
    sm.on_spot_tick(100_080.0, WS_NORMAL_NS + 110 * NS_PER_SEC)
    book_lock = (BookTop(0.54, 0.55, 100, 100), BookTop(0.45, 0.46, 100, 100))
    acts_lock = sm.decide(WS_NORMAL_NS + 110 * NS_PER_SEC, *book_lock)
    assert len(acts_lock) == 1
    assert isinstance(acts_lock[0], PlaceMakerBid)
    assert acts_lock[0].outcome == "Down"
    assert acts_lock[0].price == pytest.approx(0.45)
    assert acts_lock[0].intent == OrderIntent.TP_LOCK

    # Fill Leg 2 -> immediate mid-window MERGE locks +$0.20/sh risk-free profit!
    sm.on_fill(
        "Down",
        5.0,
        0.45,
        False,
        WS_NORMAL_NS + 115 * NS_PER_SEC,
        intent=OrderIntent.TP_LOCK,
    )
    merge_act = sm.check_merge(WS_NORMAL_NS + 115 * NS_PER_SEC)
    assert isinstance(merge_act, RequestMerge)
    assert merge_act.matched_shares == pytest.approx(5.0)
    sm.on_merge_complete(5.0)
    assert sm.merged_shares == pytest.approx(5.0)
    assert sm.up_shares == pytest.approx(0.0)
    assert sm.dn_shares == pytest.approx(0.0)


def test_regime_tracker_auto_switches_on_vol_loss_streak_and_late_us() -> None:
    tracker = AlmachBtc5mRegimeTracker()
    params = AlmachBtc5mParams(
        mode_b_enter_sigma_1m_bps=30.0,
        mode_b_exit_sigma_1m_bps=20.0,
        mode_b_enter_consecutive_losses=3,
        mode_b_min_windows=2,
    )

    # Normal calm hour -> Mode A
    assert tracker.resolve_window_mode(
        window_start_ns=WS_NORMAL_NS, sigma_1m_bps=15.0, params=params
    ) == "mode_a"

    # Late US hour (22:00 UTC) -> falls back to Mode B window-locally
    assert tracker.resolve_window_mode(
        window_start_ns=WS_LATE_US_NS, sigma_1m_bps=15.0, params=params
    ) == "mode_b"

    # 3 consecutive Mode A losses -> switches active regime to Mode B
    for _ in range(3):
        tracker.on_window_settled(
            window_mode="mode_a",
            net_pnl=-4.0,
            total_cost=4.5,
            sigma_1m_bps=16.0,
            params=params,
        )
    assert tracker.active_regime == "mode_b"
    assert tracker.resolve_window_mode(
        window_start_ns=WS_NORMAL_NS, sigma_1m_bps=16.0, params=params
    ) == "mode_b"

    # Hysteresis: after mode_b_min_windows=2 calm Mode B windows -> returns to Mode A
    for _ in range(2):
        tracker.on_window_settled(
            window_mode="mode_b",
            net_pnl=1.0,
            total_cost=4.0,
            sigma_1m_bps=16.0,
            params=params,
        )
    assert tracker.active_regime == "mode_a"

    # High-vol spike (>= 30 bp/min) -> instant hot-swap to Mode B
    assert tracker.resolve_window_mode(
        window_start_ns=WS_NORMAL_NS, sigma_1m_bps=35.0, params=params
    ) == "mode_b"


def test_adverse_only_cancel_on_move() -> None:
    sm = _make_sm(adverse_shock_1s_bps=3.0)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_400.0, WS_NORMAL_NS + 60 * NS_PER_SEC)
    sm.on_order_acked("b1", "Up", 0.86, 5.0, OrderIntent.BUILD, WS_NORMAL_NS + 60 * NS_PER_SEC)

    # Favorable upward jump (+5 bp in 1s) must NOT cancel resting Up bid
    acts_fav = sm.on_spot_tick(100_450.0, WS_NORMAL_NS + 61 * NS_PER_SEC)
    assert acts_fav == []

    # Adverse downward drop (-4 bp in 1s) MUST cancel immediately
    acts_adv = sm.on_spot_tick(100_405.0, WS_NORMAL_NS + 62 * NS_PER_SEC)
    assert len(acts_adv) == 1
    assert isinstance(acts_adv[0], CancelOrder)
    assert acts_adv[0].reason == "cancel_on_move"


def test_overpriced_resting_bid_cancels_when_book_drops() -> None:
    sm = _make_sm(sticky_resting_bid=True, lazy_requote_max_ticks=2)
    sm.set_spot_open(100_000.0)
    sm.on_spot_tick(100_500.0, WS_NORMAL_NS + 60 * NS_PER_SEC)
    sm.on_order_acked("b1", "Up", 0.90, 5.0, OrderIntent.BUILD, WS_NORMAL_NS + 60 * NS_PER_SEC)
    sm.on_order_venue_accepted("b1", WS_NORMAL_NS + 60 * NS_PER_SEC)

    # Book drops to 0.85 (> 2 ticks below 0.90): MUST cancel immediately (never sit overpriced!)
    book_drop = (BookTop(0.85, 0.86, 100, 100), BookTop(0.14, 0.15, 100, 100))
    acts = sm.decide(WS_NORMAL_NS + 61 * NS_PER_SEC, *book_drop)
    assert len(acts) == 1
    assert isinstance(acts[0], CancelOrder)
    assert acts[0].reason == "requote_down"


def test_paper_config_loads_and_registers_cleanly_in_shadow_paper() -> None:
    params = load_params(REPO_ROOT / "config/research/btc_5m_almach_paper.json")
    assert params.strategy_type == "almach_btc5m"
    assert params.almach_btc5m is not None
    parsed = AlmachBtc5mParams(**params.almach_btc5m)
    assert parsed.mode_a_entry_mode == "hybrid"
    assert parsed.mode_a_min_price == pytest.approx(0.85)
    assert parsed.mode_a_max_price == pytest.approx(0.97)
    assert parsed.max_window_lead_flips == 2
    assert parsed.sl_enabled is True
    assert parsed.soft_sl_enabled is False
    assert parsed.mode_a_tp_lock_enabled is True

    reg = default_registry()
    spec = reg.get("almach_btc5m")
    assert spec.strategy_cls is AlmachBtc5mStrategy
    assert spec.requires_binance_feed is True

    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=params,
        strategy_id=StrategyId("POLY-PAPER-BTC5M-ALMACH"),
        strategy_label="Almach-5m-Paper",
    )
    strat = reg.create_strategy(cfg, mode="paper", use_binance_feed=True)
    assert isinstance(strat, ShadowPaperBuyOnlyMMStrategy)
    assert strat.use_binance_feed is True
    with pytest.raises(RuntimeError, match="must NEVER submit"):
        strat.submit_order(object())


def test_tp_lock_hysteresis_never_cancels_on_no_add_higher() -> None:
    """Regression: 1-tick flicker 0.04 -> 0.05 must NOT fall through to BUILD/no_add_higher."""
    sm = _make_sm(
        mode_a_entry_mode="taker_fak",
        mode_a_allow_add_higher=False,
        mode_a_tp_lock_enabled=True,
        mode_a_tp_max_opp_price=0.04,
        mode_a_tp_min_margin_cents=0.03,
        mode_a_tp_min_tau_sec=25.0,
        mode_a_tp_cancel_hyst_cents=0.04,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sm.set_spot_open(100_000.0)
    t_fill = WS_NORMAL_NS + 100 * NS_PER_SEC
    sm.on_spot_tick(100_400.0, t_fill)
    sm.on_fill("Up", 5.0, 0.90, True, t_fill, intent=OrderIntent.BUILD)

    # Opposite bid hits 0.04 -> place resting TP_LOCK bid on Down @ 0.04
    t_tp = WS_NORMAL_NS + 140 * NS_PER_SEC
    book_tp = (BookTop(0.95, 0.96, 100, 100), BookTop(0.04, 0.05, 100, 100))
    acts_tp = sm.decide(t_tp, *book_tp)
    assert len(acts_tp) == 1
    assert isinstance(acts_tp[0], PlaceMakerBid)
    assert acts_tp[0].outcome == "Down"
    assert acts_tp[0].price == pytest.approx(0.04)
    assert acts_tp[0].intent == OrderIntent.TP_LOCK

    sm.on_order_acked("tp1", "Down", 0.04, 5.0, OrderIntent.TP_LOCK, t_tp)
    sm.on_order_venue_accepted("tp1", t_tp)

    # 1-tick & 2-tick flicker (0.05, 0.06 <= 0.04 + 0.04) -> MUST keep TP_LOCK resting!
    for idx, opp_bid in enumerate((0.05, 0.06, 0.08), start=1):
        book_flicker = (
            BookTop(round(0.99 - opp_bid, 2), round(1.00 - opp_bid, 2), 100, 100),
            BookTop(opp_bid, round(opp_bid + 0.01, 2), 100, 100),
        )
        acts_keep = sm.decide(t_tp + idx * NS_PER_SEC, *book_flicker)
        assert acts_keep == [], f"TP_LOCK unexpectedly canceled at opp_bid={opp_bid}: {acts_keep}"

    # Opposite bid jumps past hysteresis (0.09 > 0.08) -> clean hedge_condition_cleared cancel
    book_far = (BookTop(0.90, 0.91, 100, 100), BookTop(0.09, 0.10, 100, 100))
    acts_clear = sm.decide(t_tp + 5 * NS_PER_SEC, *book_far)
    assert len(acts_clear) == 1
    assert isinstance(acts_clear[0], CancelOrder)
    assert acts_clear[0].reason == "hedge_condition_cleared"
    assert acts_clear[0].reason != "no_add_higher"


def test_live_and_paper_configs_have_capped_hard_sl_and_tp_hysteresis() -> None:
    """Verify Almach v3 live stays Phase 1 pure Mode A while paper tests Dual-Band."""
    for rel_path, expect_regime, expect_mode_b in (
        ("config/research/btc_5m_almach_live.json", "mode_a", False),
        ("config/research/btc_5m_almach_paper.json", "dual_band", True),
    ):
        params = load_params(REPO_ROOT / rel_path)
        assert params.vol_iv_scale == pytest.approx(1.0)
        assert params.almach_btc5m is not None
        parsed = AlmachBtc5mParams(**params.almach_btc5m)
        assert parsed.mode_a_entry_mode == "hybrid"
        assert parsed.regime_mode == expect_regime
        assert parsed.mode_b_enabled is expect_mode_b
        assert parsed.mode_b_min_price == pytest.approx(0.20)
        assert parsed.mode_b_max_price == pytest.approx(0.40)
        assert parsed.mode_b_leg2_max_price == pytest.approx(0.92)
        assert parsed.hard_sl_opp_price == pytest.approx(0.48)
        assert parsed.hard_sl_fair_prob == pytest.approx(0.46)
        assert parsed.hard_sl_max_taker_price == pytest.approx(0.82)
        assert parsed.hard_sl_force_loss_cents == pytest.approx(0.48)
        assert parsed.mode_a_tp_cancel_hyst_cents == pytest.approx(0.04)
        assert parsed.mode_a_tp_max_opp_price == pytest.approx(0.03)
        assert parsed.max_window_lead_flips == 2


def test_almach_v3_m03_no_double_iv_discount_and_r01_hard_sl_triggers() -> None:
    """M-03: real RollingSubsampledVolEstimator is NOT double-discounted; R-01 Hard-SL binds."""
    from poly_mm.pricing import RollingSubsampledVolEstimator

    t0 = 1_765_094_400 * NS_PER_SEC
    vol_est = RollingSubsampledVolEstimator(
        lookback_sec=900.0,
        fast_lookback_sec=180.0,
        sample_sec=15.0,
        default_sigma_1m_bps=16.0,
        min_sigma_1m_bps=8.0,
        max_sigma_1m_bps=80.0,
        iv_scale=0.80,
    )
    # Even when iv_scale=0.80, Almach reads realized_sigma_1m_bps directly (16.0, NOT 12.8!)
    p = AlmachBtc5mParams(
        mode_a_vol_scale=0.85,
        mode_b_vol_scale=1.00,
        hard_sl_loss_cents=0.31,
        hard_sl_opp_price=0.48,
        hard_sl_fair_prob=0.46,
        hard_sl_max_taker_price=0.82,
        hard_sl_force_loss_cents=0.48,
        soft_sl_enabled=False,
        regime_mode="mode_a",
        mode_b_enabled=False,
    )
    sm = AlmachBtc5mStateMachine(
        condition_id="0xm03_r01",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * NS_PER_SEC,
        params=p,
        vol_estimator=vol_est,
    )
    assert sm._current_sigma_1m_bps() == pytest.approx(16.0)

    # Enter Up @ 0.85 (5sh), then slow grind reversal -> opp_ask=0.65 (hard_loss=0.50 >= 0.48 force)
    sm.set_spot_open(50000.0)
    sm.on_spot_tick(50100.0, t0 + 60 * NS_PER_SEC)
    sm.on_fill("Up", 5.0, 0.85, False, t0 + 60 * NS_PER_SEC, intent=OrderIntent.BUILD)
    # Spot drops modestly (opp_vel < 5bp), but force_loss=0.50 >= 0.48 MUST fire Hard-SL!
    sm.on_spot_tick(49980.0, t0 + 180 * NS_PER_SEC)
    acts = sm.decide(
        t0 + 180 * NS_PER_SEC,
        BookTop(0.34, 0.35, 100, 100),
        BookTop(0.64, 0.65, 100, 100),
    )
    assert any(isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL for a in acts)
    sl_act = next(a for a in acts if isinstance(a, PlaceTakerBuy))
    assert sl_act.outcome == "Down"
    assert sl_act.max_price <= 0.82 + 1e-9


def test_almach_v3_m01_partial_fill_kept_m04_0tick_down_and_r02_sl_cancel_hygiene() -> None:
    """M-01 partial fill stays alive; M-04 1-tick down cancels; R-02 SL cancel hygiene."""
    t0 = 1_765_094_400 * NS_PER_SEC
    sm = _make_sm(
        ws_ns=t0,
        we_ns=t0 + 300 * NS_PER_SEC,
        order_size=5.0,
        max_net_shares=5.0,
        min_order_shares=5.0,
        mode_a_entry_mode="maker",
        mode_a_start_sec=30.0,
        mode_a_min_price=0.85,
        mode_a_allow_add_higher=False,
        mode_a_tp_lock_enabled=True,
        mode_a_tp_max_opp_price=0.04,
        mode_a_tp_min_margin_cents=0.03,
        lazy_requote_max_ticks=2,
        regime_mode="mode_a",
        mode_b_enabled=False,
    )
    sm.set_spot_open(50000.0)
    sm.on_spot_tick(50250.0, t0 + 60 * NS_PER_SEC)

    # Submit 5sh Maker bid @ 0.88
    book_88 = (BookTop(0.88, 0.89, 100, 100), BookTop(0.11, 0.12, 100, 100))
    acts = sm.decide(t0 + 60 * NS_PER_SEC, *book_88)
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked("CID-1", "Up", 0.88, 5.0, OrderIntent.BUILD, t0 + 60 * NS_PER_SEC)
    sm.on_order_venue_accepted("CID-1", t0 + 60 * NS_PER_SEC)

    # Partial fill of 2.0 sh (remaining 3.0 sh < min_order_shares 5.0!) -> MUST NOT self-cancel!
    sm.on_fill(
        "Up", 2.0, 0.88, False, t0 + 61 * NS_PER_SEC, client_order_id="CID-1", order_closed=False
    )
    assert sm.active_order is not None
    assert sm.active_order.size == pytest.approx(3.0)
    acts_keep = sm.decide(t0 + 62 * NS_PER_SEC, *book_88)
    assert acts_keep == []

    # M-04: 1-tick book drop (0.88 -> 0.87) MUST cancel immediately (0-tick downward tolerance)
    book_87 = (BookTop(0.87, 0.88, 100, 100), BookTop(0.12, 0.13, 100, 100))
    acts_dn = sm.decide(t0 + 63 * NS_PER_SEC, *book_87)
    assert len(acts_dn) == 1 and isinstance(acts_dn[0], CancelOrder)
    assert acts_dn[0].reason == "requote_down"
    sm.on_order_canceled("CID-1")

    # R-02: Finish 5sh position, simulate canceled SL, then TP_LOCK fill -> tp_cycles=1, sl_exits=0!
    sm.on_fill("Up", 3.0, 0.87, False, t0 + 64 * NS_PER_SEC, intent=OrderIntent.BUILD)
    sm._in_sl = True
    sm.on_taker_submitted("SL-1", t0 + 70 * NS_PER_SEC, 5.0, OrderIntent.HARD_SL)
    sm.on_order_rejected("SL-1", "no_match", t0 + 71 * NS_PER_SEC, OrderIntent.HARD_SL)
    assert sm._in_sl is False
    sm.on_fill("Down", 5.0, 0.03, False, t0 + 80 * NS_PER_SEC, intent=OrderIntent.TP_LOCK)
    assert sm.tp_cycles == 1
    assert sm.sl_exits == 0


def test_almach_v3_hybrid_fallback_and_dual_band_mode_b_barbell() -> None:
    """M-08 Hybrid FAK fallback + Arch 3 dual_band early Mode B [0.20,0.40] & Pair-Arb >0.55."""
    from poly_mm.intel import MarketIntelSnapshot

    t0 = 1_765_094_400 * NS_PER_SEC
    v3_kwargs: dict[str, object] = {
        "order_size": 5.0,
        "max_net_shares": 10.0,
        "min_order_shares": 5.0,
        "mode_a_entry_mode": "hybrid",
        "hybrid_fak_max_tau_sec": 65.0,
        "hybrid_fak_min_edge_bs": 0.02,
        "mode_a_start_sec": 60.0,
        "mode_a_cutoff_sec": 35.0,
        "mode_a_min_price": 0.85,
        "mode_a_max_price": 0.97,
        "mode_b_enabled": True,
        "mode_b_start_sec": 15.0,
        "mode_b_cutoff_sec": 180.0,
        "mode_b_min_price": 0.20,
        "mode_b_max_price": 0.40,
        "mode_b_min_edge_bs": 0.02,
        "mode_b_max_pair_cost": 0.92,
        "mode_b_leg2_max_price": 0.92,
        "mode_b_max_net_shares": 5.0,
        "mode_b_vol_regimes": ("ELEVATED", "EXTREME"),
        "mode_b_max_rv15_bps": 20.0,
        "regime_mode": "dual_band",
        "max_window_lead_flips": 2,
    }
    sm = _make_sm(ws_ns=t0, we_ns=t0 + 300 * NS_PER_SEC, sigma_1m_bps=12.0, **v3_kwargs)
    sm.set_spot_open(50000.0)
    snap_elev = MarketIntelSnapshot(
        symbol="BTC",
        ts_ns=t0 + 25 * NS_PER_SEC,
        binance_ts_ns=t0 + 25 * NS_PER_SEC,
        vol_regime="ELEVATED",
        eff_vol_bps=10.0,
        perp_ofi_5m=-0.20,
    )
    sm.set_intel_snapshot(snap_elev)

    # 1) Early t=25s, ELEVATED vol, underdog Down @ 0.30 with positive BS edge -> Mode B bid!
    sm.on_spot_tick(50015.0, t0 + 25 * NS_PER_SEC)
    book_mb = (BookTop(0.69, 0.70, 100, 100), BookTop(0.30, 0.31, 100, 100))
    acts_mb = sm.decide(t0 + 25 * NS_PER_SEC, *book_mb)
    assert len(acts_mb) == 1 and isinstance(acts_mb[0], PlaceMakerBid)
    assert acts_mb[0].outcome == "Down" and acts_mb[0].price == pytest.approx(0.30)
    assert sm.window_mode == "mode_b"

    # Fill Leg-1 Down @ 0.30 (5sh) -> B-03 allows Leg-2 Up @ 0.60 (> 0.55!) because 0.30+0.60<=0.92
    sm.on_fill("Down", 5.0, 0.30, False, t0 + 30 * NS_PER_SEC, intent=OrderIntent.BUILD)
    book_pair = (BookTop(0.60, 0.61, 100, 100), BookTop(0.39, 0.40, 100, 100))
    acts_pair = sm.decide(t0 + 50 * NS_PER_SEC, *book_pair)
    assert len(acts_pair) == 1 and isinstance(acts_pair[0], PlaceMakerBid)
    assert acts_pair[0].outcome == "Up" and acts_pair[0].intent == OrderIntent.TP_LOCK
    assert acts_pair[0].price == pytest.approx(0.60)

    # 2) Separate window: Mode A Hybrid quotes Maker first (with perp_ofi stepback -1 tick)
    # and escalates to capped FAK when tau <= 65s with strong edge
    sm2 = _make_sm(ws_ns=t0, we_ns=t0 + 300 * NS_PER_SEC, sigma_1m_bps=12.0, **v3_kwargs)
    sm2.set_spot_open(50000.0)
    sm2.set_intel_snapshot(
        MarketIntelSnapshot(
            symbol="BTC",
            ts_ns=t0 + 100 * NS_PER_SEC,
            binance_ts_ns=t0 + 100 * NS_PER_SEC,
            vol_regime="NORMAL",
            eff_vol_bps=6.5,
            perp_ofi_5m=-0.20,
        )
    )
    sm2.on_spot_tick(50300.0, t0 + 100 * NS_PER_SEC)
    book_ma = (BookTop(0.88, 0.89, 100, 100), BookTop(0.11, 0.12, 100, 100))
    acts_ma = sm2.decide(t0 + 100 * NS_PER_SEC, *book_ma)
    assert len(acts_ma) == 1 and isinstance(acts_ma[0], PlaceMakerBid)
    # perp_ofi_5m=-0.20 < -0.05 -> +1 tick stepback (0.88 -> 0.87)
    assert acts_ma[0].price == pytest.approx(0.87)

    # At tau=50s (<= 65s) with high edge -> Hybrid escalates to capped FAK BUY
    sm2.on_spot_tick(50300.0, t0 + 250 * NS_PER_SEC)
    acts_fak = sm2.decide(t0 + 250 * NS_PER_SEC, *book_ma)
    assert len(acts_fak) == 1 and isinstance(acts_fak[0], PlaceTakerBuy)
    assert acts_fak[0].intent == OrderIntent.BUILD
    # Separate _pending_taker_build_id must NOT block HARD_SL
    sm2.on_taker_submitted("BLD-1", t0 + 250 * NS_PER_SEC, 5.0, OrderIntent.BUILD)
    assert sm2._is_taker_build_inflight(t0 + 251 * NS_PER_SEC) is True
    assert sm2._is_taker_sl_inflight(t0 + 251 * NS_PER_SEC) is False


def test_almach_v3_sm_timer_cancels_resting_bid_past_cutoff() -> None:
    """M-02: BuyOnlyFavoriteMMStrategy.on_time_event('sm_timer') invokes sm.on_timer safely."""
    from types import SimpleNamespace

    from poly_mm.strategy import _WindowContext

    params = load_params(REPO_ROOT / "config/research/btc_5m_almach_live.json")
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        params=params,
        strategy_id=StrategyId("POLY-ALMACH-TIMER-TEST"),
    )
    strat = AlmachBtc5mStrategy(cfg, use_binance_feed=True)
    t0 = WS_NORMAL_NS
    sm = strat._create_state_machine(
        condition_id="0xtimer",
        window_start_ns=t0,
        window_end_ns=t0 + 300 * NS_PER_SEC,
    )
    sm.on_order_acked("CID-TIMER", "Up", 0.88, 5.0, OrderIntent.BUILD, t0 + 100 * NS_PER_SEC)
    ctx = _WindowContext(
        condition_id="0xtimer",
        up_instrument_id=InstrumentId.from_str("0xtimer-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("0xtimer-dn.POLYMARKET"),
        sm=sm,  # type: ignore[arg-type]
    )
    strat._windows["0xtimer"] = ctx
    executed: list[object] = []
    strat._execute_actions = lambda _c, acts, _ts: executed.extend(acts)  # type: ignore[method-assign]
    strat.on_time_event(SimpleNamespace(name="sm_timer", ts_event=t0 + 270 * NS_PER_SEC))
    assert any(
        isinstance(a, CancelOrder) and a.reason == "entry_cutoff" for a in executed
    )
