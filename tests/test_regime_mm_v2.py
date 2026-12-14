"""Unit, protocol, shadow-paper, manifest, and BacktestEngine tests for regime_mm_v2."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from nautilus_trader.model import InstrumentId, StrategyId

from poly_mm import state_machine as sm
from poly_mm.analytics.catalog_backtest import run_framework_backtest
from poly_mm.backtest import NS_PER_SEC, generate_multi_regime_windows
from poly_mm.config import BuyOnlyMMConfig, load_params
from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker, effective_taker_ask
from poly_mm.paper import ShadowPaperBuyOnlyMMStrategy
from poly_mm.pricing import SpotTwapTracker
from poly_mm.regime_mm_v2 import (
    RegimeAdaptiveMMV2Params,
    RegimeAdaptiveMMV2StateMachine,
)
from poly_mm.strategies import default_registry
from poly_mm.strategies.protocols import STRATEGY_PROTOCOLS, PolyStrategyProtocol
from poly_mm.strategies.regime_mm_v2 import RegimeAdaptiveMMV2Strategy
from poly_mm.strategies.shadow import make_shadow_strategy_class

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_V2_5M = REPO_ROOT / "config" / "research" / "btc_5m_regime_mm_v2_paper.json"
CFG_V1_5M_LIVE = REPO_ROOT / "config" / "research" / "btc_5m_regime_mm_live.json"
MANIFEST_HYBRID = REPO_ROOT / "config" / "research" / "live_service_btc_hybrid_1h_har.json"

BASE_START_SEC = 1_796_688_000  # 2026-12-08 00:00:00 UTC
BASE_START_NS = BASE_START_SEC * NS_PER_SEC


def _make_bars(
    *,
    end_sec: int,
    n_bars: int = 80,
    start_price: float = 47_500.0,
    step_bps: float = 12.0,
    alternating: bool = False,
) -> list[Closed1mBar]:
    bars: list[Closed1mBar] = []
    px = start_price
    start_ms = (end_sec - n_bars * 60) * 1_000
    for i in range(n_bars):
        if alternating:
            sign = 1.0 if i % 2 == 0 else -1.0
        else:
            sign = 1.0 if ((i // 8) % 2 == 0) else -1.0
        nxt = px * math.exp((sign * step_bps) / 1e4)
        bars.append(
            Closed1mBar(
                open_ms=start_ms + i * 60_000,
                open=px,
                high=max(px, nxt) * 1.0004,
                low=min(px, nxt) * 0.9996,
                close=nxt,
                volume=100.0,
                taker_buy_base=52.0 if sign > 0 else 48.0,
            )
        )
        px = nxt
    return bars


# ---------------------------------------------------------------------------
# 1. Config Validation & Manifest Integrity
# ---------------------------------------------------------------------------


def test_v2_paper_config_validates_cleanly() -> None:
    assert CFG_V2_5M.exists()
    params = load_params(CFG_V2_5M)
    assert params.strategy_type == "regime_mm_v2"
    assert params.execution_family == "regime_mm"
    assert params.strategy_label == "Regime-MM-5m-v2"
    assert params.clip_shares == pytest.approx(5.0)
    assert params.max_net_shares == pytest.approx(5.0)
    assert params.entry_cutoff_sec == pytest.approx(120.0)
    assert params.entry_cutoff_pct == pytest.approx(0.60)
    assert params.regime_mm_v2 is not None

    v2_params = RegimeAdaptiveMMV2Params.model_validate(params.regime_mm_v2)
    assert v2_params.entry_cutoff_sec == pytest.approx(120.0)
    assert v2_params.preopen_taker_slip_cap == pytest.approx(0.04)
    assert v2_params.preopen_min_ev == pytest.approx(0.04)
    assert v2_params.min_taker_ev == pytest.approx(0.035)
    assert v2_params.taker_slip_cap == pytest.approx(0.02)
    assert v2_params.order_size == pytest.approx(5.0)
    assert v2_params.max_net_shares == pytest.approx(5.0)

    # Default entry_cutoff_sec on RegimeAdaptiveMMV2Params is 120.0
    assert RegimeAdaptiveMMV2Params().entry_cutoff_sec == pytest.approx(120.0)


def test_hybrid_manifest_has_v2_paper_slot_and_preserves_v1_live_slot() -> None:
    manifest = json.loads(MANIFEST_HYBRID.read_text(encoding="utf-8"))
    slots = {s["id"]: s for s in manifest["strategies"]}

    assert "POLY-PAPER-RGMM5M-V2" in slots
    v2_slot = slots["POLY-PAPER-RGMM5M-V2"]
    assert v2_slot["label"] == "Regime-MM-5m-v2"
    assert v2_slot["config"] == "config/research/btc_5m_regime_mm_v2_paper.json"
    assert v2_slot["mode"] == "paper"
    assert v2_slot["risk_group"] == "low_risk"
    assert v2_slot["enabled"] is True
    assert v2_slot["use_binance_feed"] is True
    assert v2_slot["tg_notify_fills"] is False
    assert v2_slot["tg_notify_settlements"] is False
    assert v2_slot["tg_notify_circuit_breakers"] is False
    assert sum(s["id"] == "POLY-PAPER-RGMM5M-V2" for s in manifest["strategies"]) == 1

    # V1 live slot and config remain intact
    assert "POLY-LIVE-RGMM5M" in slots
    v1_slot = slots["POLY-LIVE-RGMM5M"]
    assert v1_slot["mode"] == "live"
    assert v1_slot["config"] == "config/research/btc_5m_regime_mm_live.json"
    assert v1_slot["allocated_budget_pct"] == pytest.approx(0.12)

    v1_raw = json.loads(CFG_V1_5M_LIVE.read_text(encoding="utf-8"))
    assert v1_raw["strategy_type"] == "regime_mm"
    assert v1_raw["entry_cutoff_sec"] == pytest.approx(35.0)


# ---------------------------------------------------------------------------
# 2. Registry & 6 PolyStrategyProtocol Checks (Live + ShadowPaper)
# ---------------------------------------------------------------------------


def test_registry_and_all_six_protocols_live_and_shadow_paper() -> None:
    registry = default_registry()
    assert "regime_mm_v2" in registry
    spec = registry.get("regime_mm_v2")
    assert spec.strategy_cls is RegimeAdaptiveMMV2Strategy
    assert spec.requires_binance_feed is True
    assert spec.strategy_version == "2.0.0"

    report = registry.validate_protocols("regime_mm_v2")
    assert report.conforms_all is True
    assert report.shadow_conforms_all is True
    assert report.is_nautilus_strategy is True
    assert report.missing_members == ()
    assert len(report.protocols) == 6
    assert all(report.protocols.values())

    params = load_params(CFG_V2_5M)
    cfg = BuyOnlyMMConfig(
        spot_instrument_id=InstrumentId.from_str("BTCUSDT.BINANCE"),
        up_instrument_id=InstrumentId.from_str("cond-up.POLYMARKET"),
        down_instrument_id=InstrumentId.from_str("cond-dn.POLYMARKET"),
        condition_id="cond-v2-proto",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        strategy_id=StrategyId("POLY-PAPER-RGMM5M-V2"),
    )

    live = registry.create_strategy(cfg, mode="live")
    shadow = registry.create_strategy(cfg, mode="paper", virtual_bankroll_usdc=100.0)
    assert type(live) is RegimeAdaptiveMMV2Strategy
    assert isinstance(shadow, ShadowPaperBuyOnlyMMStrategy)
    assert isinstance(shadow, RegimeAdaptiveMMV2Strategy)
    assert type(shadow) is make_shadow_strategy_class(RegimeAdaptiveMMV2Strategy)

    for inst in (live, shadow):
        assert isinstance(inst, PolyStrategyProtocol)
        for proto_name, proto_cls in STRATEGY_PROTOCOLS:
            assert isinstance(inst, proto_cls), f"Missing protocol: {proto_name}"

    sm_built = live._build_window_state_machine(
        condition_id="cid-v2",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
    )
    assert isinstance(sm_built, RegimeAdaptiveMMV2StateMachine)
    assert sm_built.params.preopen_taker_slip_cap == pytest.approx(0.04)
    assert sm_built.params.entry_cutoff_sec == pytest.approx(120.0)


# ---------------------------------------------------------------------------
# 3. Pre-Open Taker Slip Cap (+4c with EV Cap Guard) & 120s Tail Cutoff
# ---------------------------------------------------------------------------


def _setup_preopen_machine(
    *,
    spot_surge_usd: float,
    preopen_taker_slip_cap: float | None = 0.04,
    preopen_min_ev: float = 0.04,
) -> tuple[RegimeAdaptiveMMV2StateMachine, int]:
    tracker = HarMr1hTracker()
    bars = _make_bars(end_sec=BASE_START_SEC - 60, n_bars=70, start_price=47_500.0, step_bps=12.0)
    tracker.seed_closed_1m_bars(bars)
    twap = SpotTwapTracker(window_sec=90.0)
    for sec in range(-60, -10, 2):
        twap.update(47_500.0, (BASE_START_SEC + sec) * 1_000)

    params = RegimeAdaptiveMMV2Params(
        interval_mins=5,
        preopen_enabled=True,
        preopen_min_delta_bps=6.0,
        preopen_min_ev=preopen_min_ev,
        preopen_min_price=0.48,
        preopen_max_price=0.65,
        taker_slip_cap=0.02,
        preopen_taker_slip_cap=preopen_taker_slip_cap,
        order_size=5.0,
        max_net_shares=5.0,
        min_order_shares=5.0,
    )
    machine = RegimeAdaptiveMMV2StateMachine(
        condition_id="cid-v2-preopen",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=tracker,
        twap_tracker=twap,
    )
    t_pre = BASE_START_NS - 5 * NS_PER_SEC
    machine.on_spot_tick(47_500.0 + spot_surge_usd, t_pre)
    return machine, t_pre


def test_preopen_taker_slip_cap_high_ev_allows_4c_and_low_ev_clamped_by_ev_cap() -> None:
    # A. Huge spot surge -> high p_up (~0.80+), ask=0.53 -> full +0.04 slip cap (max_price=0.57)
    m_high, t_pre = _setup_preopen_machine(spot_surge_usd=180.0, preopen_taker_slip_cap=0.04)
    acts_high = m_high.on_book_update(
        t_pre,
        sm.BookTop(bid=0.51, ask=0.53, bid_size=50.0, ask_size=50.0),
        sm.BookTop(bid=0.47, ask=0.49, bid_size=50.0, ask_size=50.0),
    )
    assert len(acts_high) == 1 and isinstance(acts_high[0], sm.PlaceTakerBuy)
    assert acts_high[0].max_price == pytest.approx(0.57)
    assert m_high.last_signal_ask == pytest.approx(0.53)

    # B. Moderate spot surge -> p_up ~ 0.61-0.63 at ask=0.53:
    #    EV at 0.53 is high enough to enter (>= 0.04), yet +4c (0.57) would violate ev_cap!
    #    Verify ev_cap truncates cap_px strictly below 0.57 and preserves min_ev.
    m_mod, t_pre_mod = _setup_preopen_machine(spot_surge_usd=48.0, preopen_taker_slip_cap=0.04)
    fv_probe = m_mod._compute_fair_value(
        spot_px=47_548.0,
        ts_ns=t_pre_mod,
        regime_snap=m_mod.evaluate_regime(t_pre_mod),
    )
    assert fv_probe is not None
    # Pick ask near p_up - min_ev - ~0.025 so +1-2c fits EV, while +0.04 violates EV
    target_ask = round(fv_probe.p_up - 0.058, 2)
    target_ask = max(0.49, min(0.61, target_ask))
    acts_mod = m_mod.on_book_update(
        t_pre_mod,
        sm.BookTop(bid=target_ask - 0.02, ask=target_ask, bid_size=50.0, ask_size=50.0),
        sm.BookTop(
            bid=round(1.0 - target_ask, 2),
            ask=round(1.0 - (target_ask - 0.02), 2),
            bid_size=50.0,
            ask_size=50.0,
        ),
    )
    assert len(acts_mod) == 1 and isinstance(acts_mod[0], sm.PlaceTakerBuy)
    cap_px = acts_mod[0].max_price
    assert cap_px < round(target_ask + 0.04, 4)
    assert effective_taker_ask(cap_px, m_mod.params.taker_fee_theta) <= (
        fv_probe.p_up - m_mod.params.preopen_min_ev + 1e-9
    )


def test_tail_entry_cutoff_120s_blocks_at_185s_and_window_mode_tracks_regime() -> None:
    tracker = HarMr1hTracker()
    bars = _make_bars(
        end_sec=BASE_START_SEC, n_bars=80, start_price=47_500.0, step_bps=14.0, alternating=False
    )
    tracker.seed_closed_1m_bars(bars, now_ns=BASE_START_NS)

    params = RegimeAdaptiveMMV2Params.model_validate(
        load_params(CFG_V2_5M).regime_mm_v2
    )
    machine = RegimeAdaptiveMMV2StateMachine(
        condition_id="cid-v2-cutoff",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=tracker,
    )

    # t_rel = 185s -> tau = 115s <= 120s -> blocked by entry_cutoff!
    t185 = BASE_START_NS + 185 * NS_PER_SEC
    spot_up = bars[-1].close * 1.0035
    machine.on_spot_tick(spot_up, t185)
    up_bk = sm.BookTop(bid=0.60, ask=0.62, bid_size=50.0, ask_size=50.0)
    dn_bk = sm.BookTop(bid=0.38, ask=0.40, bid_size=50.0, ask_size=50.0)
    acts_late = machine.on_book_update(t185, up_bk, dn_bk)
    assert acts_late == []
    assert machine.blocked_by_reason.get("entry_cutoff", 0) >= 1

    # Fresh machine at t_rel = 40s (tau = 260s > 120s) -> TREND_SYMMETRIC signal fires
    machine2 = RegimeAdaptiveMMV2StateMachine(
        condition_id="cid-v2-trend",
        window_start_ns=BASE_START_NS,
        window_end_ns=BASE_START_NS + 300 * NS_PER_SEC,
        params=params,
        tracker=tracker,
    )
    t40 = BASE_START_NS + 40 * NS_PER_SEC
    machine2.on_spot_tick(spot_up, t40)
    acts_ok = machine2.on_book_update(t40, up_bk, dn_bk)
    assert len(acts_ok) == 1 and isinstance(acts_ok[0], sm.PlaceTakerBuy)
    # In TREND_SYMMETRIC, taker_slip_cap=0.02 applies (not preopen_taker_slip_cap=0.04)
    assert acts_ok[0].max_price == pytest.approx(0.64)
    assert machine2.last_signal_ask == pytest.approx(0.62)
    assert machine2.window_mode == "TREND_SYMMETRIC"

    machine2.on_taker_submitted("V2-1", t40, shares=acts_ok[0].shares, intent=sm.OrderIntent.BUILD)
    machine2.on_fill(
        outcome="Up",
        qty=acts_ok[0].shares,
        price=0.62,
        is_taker=True,
        ts_ns=t40 + 200_000_000,
        fee=0.06,
        client_order_id="V2-1",
        intent=sm.OrderIntent.BUILD,
        order_closed=True,
    )
    assert machine2.entry_regime == "TREND_SYMMETRIC"
    assert machine2.window_mode == "TREND_SYMMETRIC"
    snap = machine2.pricing_snapshot()
    metrics = machine2.get_metrics()
    assert snap["last_signal_ask"] == pytest.approx(0.62)
    assert snap["entry_regime"] == "TREND_SYMMETRIC"
    assert snap["window_mode"] == "TREND_SYMMETRIC"
    assert metrics["last_signal_ask"] == pytest.approx(0.62)
    assert metrics["entry_regime"] == "TREND_SYMMETRIC"
    assert metrics["window_mode"] == "TREND_SYMMETRIC"


def test_nautilus_backtest_engine_replay_v2() -> None:
    params = load_params(CFG_V2_5M)
    windows = generate_multi_regime_windows(
        n_windows=4,
        seed=42,
        interval_mins=5,
        symbol="BTC",
        default_sigma_1m_bps=12.0,
    )
    first_start_sec = windows[0].start_ns // NS_PER_SEC
    warmup_bars = _make_bars(
        end_sec=first_start_sec,
        n_bars=80,
        start_price=windows[0].spot_open,
        step_bps=12.0,
        alternating=False,
    )
    result = run_framework_backtest(
        params,
        windows=windows,
        warmup_1m_bars=warmup_bars,
        har_mr_tracker=HarMr1hTracker(),
        initial_bankroll_usdc=200.0,
        name="regime-mm-v2-e2e",
    )
    assert result.summary.n_windows == 4
    assert result.summary.sell_orders_submitted == 0
    assert result.summary.total_flips == 0
    assert result.metrics.run_info["Strategy class"] == "RegimeAdaptiveMMV2Strategy"
