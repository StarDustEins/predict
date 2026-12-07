"""Unit tests & full 40-attribute WindowStateMachine contract tests for TwapEndgameStateMachine."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from poly_mm.pricing import RollingSubsampledVolEstimator, SpotTwapTracker, polymarket_taker_fee
from poly_mm.state_machine import (
    BookTop,
    CancelOrder,
    OrderIntent,
    PlaceMakerBid,
    PlaceTakerBuy,
    WindowPhase,
)
from poly_mm.twap_endgame import TwapEndgameParams, TwapEndgameStateMachine

REPO_ROOT = Path(__file__).resolve().parents[1]
NS = 1_000_000_000


def _warm_twap_tracker(
    start_sec: int,
    price: float,
    *,
    coverage_sec: int = 60,
) -> SpotTwapTracker:
    tracker = SpotTwapTracker(window_sec=60.0, bucket_ms=200)
    t0 = start_sec - coverage_sec
    for s in range(t0, start_sec + 1):
        tracker.update(price, s * 1000)
    return tracker


def _make_sm(
    *,
    start_sec: int = 1_700_000_000,
    duration_sec: int = 300,
    params: TwapEndgameParams | None = None,
    twap_tracker: SpotTwapTracker | None = None,
    vol_estimator: RollingSubsampledVolEstimator | None = None,
) -> TwapEndgameStateMachine:
    p = params or TwapEndgameParams()
    return TwapEndgameStateMachine(
        condition_id="cond-btc-5m-test",
        window_start_ns=start_sec * NS,
        window_end_ns=(start_sec + duration_sec) * NS,
        params=p,
        vol_estimator=vol_estimator,
        twap_tracker=twap_tracker,
    )


def test_window_state_machine_full_contract() -> None:
    """Scan strategy.py and paper.py for all `sm.<attr>` usages: assert 0 missing."""
    attrs: set[str] = set()
    for rel in ("src/poly_mm/strategy.py", "src/poly_mm/paper.py"):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        attrs.update(re.findall(r"\bsm\.([a-zA-Z_][a-zA-Z0-9_]*)", text))

    assert len(attrs) >= 40, f"Expected >= 40 sm.* attributes, found {len(attrs)}"
    sm = _make_sm()
    missing = sorted(a for a in attrs if not hasattr(sm, a))
    assert missing == [], f"Missing WindowStateMachine contract attributes: {missing}"

    # Verify extra protocol helpers exist as well
    for extra in (
        "on_timer",
        "on_merge_complete",
        "set_dynamic_order_size",
        "get_metrics",
        "duration_sec",
        "abs_net",
    ):
        assert hasattr(sm, extra), f"Missing helper attribute: {extra}"


def test_params_validation_forbids_extra_and_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        TwapEndgameParams(unknown_field=123)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        TwapEndgameParams(entry_last_sec=10.0, cancel_cutoff_sec=10.0)

    with pytest.raises(ValidationError):
        TwapEndgameParams(min_entry_price=0.98, max_entry_price=0.96)

    with pytest.raises(ValidationError):
        TwapEndgameParams(min_z_score=3.0, cancel_z_score=3.5)

    with pytest.raises(ValidationError):
        TwapEndgameParams(allow_maker=False, allow_taker=False)

    with pytest.raises(ValidationError):
        TwapEndgameParams(order_size=10.0, max_net_shares=5.0)


def test_clean_open_anchor_vs_midwindow_never_fabricates_k() -> None:
    start_sec = 1_700_000_000

    # Case 1: Full 60s pre-open TWAP coverage -> clean anchor
    tracker_ok = _warm_twap_tracker(start_sec, 90_000.0, coverage_sec=60)
    sm_ok = _make_sm(start_sec=start_sec, twap_tracker=tracker_ok)
    sm_ok.on_spot_tick(90_000.0, (start_sec + 1) * NS)
    assert sm_ok.spot_open_clean is True
    assert sm_ok.spot_open == pytest.approx(90_000.0, rel=1e-6)
    assert sm_ok.open_twap_coverage_sec >= 45.0

    # Case 2: Mid-window start (no pre-open ticks) -> NEVER fabricates K
    sm_late = _make_sm(start_sec=start_sec)
    for s in range(start_sec + 180, start_sec + 280):
        sm_late.on_spot_tick(90_500.0, s * NS)
    assert sm_late.spot_open_clean is False
    assert sm_late.spot_open is None
    acts = sm_late.on_book_update(
        (start_sec + 280) * NS,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.04, ask=0.05),
    )
    assert acts == []
    assert sm_late.blocked_by_reason.get("no_clean_spot_open", 0) >= 1

    # Case 3: set_spot_open(..., clean=False) records telemetry but refuses entry
    sm_unclean = _make_sm(start_sec=start_sec)
    sm_unclean.set_spot_open(90_000.0, clean=False)
    for s in range(start_sec + 240, start_sec + 281):
        sm_unclean.on_spot_tick(90_600.0, s * NS)
    acts = sm_unclean.on_book_update(
        (start_sec + 280) * NS,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.04, ask=0.05),
    )
    assert acts == []
    assert sm_unclean.spot_open == pytest.approx(90_000.0)
    assert sm_unclean.spot_open_clean is False


def test_twap_variance_collapse_basis_buffer_and_merton_fat_tail() -> None:
    start_sec = 1_700_000_000
    params = TwapEndgameParams(
        min_sigma_1m_bps=12.0,
        vol_safety_mult=1.30,
        basis_buffer_bps=6.0,
        basis_sigma_bps=3.0,
        jump_prob=0.04,
        jump_vol_mult=3.0,
    )
    # Vol estimator with iv_scale=0.50: conservative sigma must ignore the 0.50 discount!
    vol = RollingSubsampledVolEstimator(
        default_sigma_1m_bps=20.0,
        iv_scale=0.50,
        min_sigma_1m_bps=12.0,
    )
    sm = _make_sm(start_sec=start_sec, params=params, vol_estimator=vol)
    sm.set_spot_open(100_000.0, clean=True)

    # Feed final 60s ticks: first 45s at +4 bps (within 6 bps basis buffer!), tau=15s
    for s in range(start_sec + 240, start_sec + 286):
        sm.on_spot_tick(100_040.0, s * NS)
    est = sm.last_estimate
    assert est is not None
    assert est.raw_dist_bps == pytest.approx(4.0, abs=0.1)
    assert est.net_dist_bps == 0.0
    assert est.z_score == 0.0
    assert est.p_true == 0.5
    # Verify iv_scale=0.50 did NOT understate sigma_1s_cons
    expected_cons_1m = 20.0 * 1.30
    assert est.sigma_1s_cons * math.sqrt(60.0) * 1e4 == pytest.approx(expected_cons_1m, rel=1e-3)

    # Now push locked TWAP strongly above K (+35 bps) so z > 4 at tau=15s
    sm2 = _make_sm(start_sec=start_sec, params=params, vol_estimator=vol)
    sm2.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 286):
        sm2.on_spot_tick(100_350.0, s * NS)
    est2 = sm2.last_estimate
    assert est2 is not None
    assert est2.pred_side == "Up"
    assert est2.net_dist_bps == pytest.approx(29.0, abs=0.2)
    assert est2.z_score > 4.0
    # Merton fat-tail must stay strictly below bare Gaussian CDF
    gauss = 0.5 * (1.0 + math.erf(est2.z_score / math.sqrt(2.0)))
    assert est2.p_true < gauss


def test_maker_primary_fine_tick_and_book_hygiene() -> None:
    start_sec = 1_700_000_000
    params = TwapEndgameParams(
        min_z_score=3.5,
        basis_buffer_bps=6.0,
        basis_sigma_bps=3.0,
        min_entry_price=0.95,
        max_entry_price=0.985,
        min_maker_ev=0.010,
        allow_maker=True,
        allow_taker=False,
        maker_improve_ticks=1,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sm = _make_sm(start_sec=start_sec, params=params)
    sm.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 276):
        sm.on_spot_tick(100_400.0, s * NS)

    ts = (start_sec + 275) * NS  # tau = 25s

    # Complement desync >= 0.04 blocked
    acts_desync = sm.on_book_update(
        ts,
        BookTop(bid=0.95, ask=0.97),
        BookTop(bid=0.05, ask=0.10),  # 0.95 + 0.10 = 1.05 -> desync 0.05
    )
    assert acts_desync == []
    assert sm.blocked_by_reason.get("complement_desync", 0) >= 1

    # Book mid < 0.90 blocked
    acts_low_mid = sm.on_book_update(
        ts,
        BookTop(bid=0.86, ask=0.88),
        BookTop(bid=0.12, ask=0.14),
    )
    assert acts_low_mid == []
    assert sm.blocked_by_reason.get("book_mid_too_low", 0) >= 1

    # Valid cent-tick book: bid=0.95, ask=0.97 -> improves bid by 1 tick to 0.96 (post-only)
    acts_maker = sm.on_book_update(
        ts,
        BookTop(bid=0.95, ask=0.97),
        BookTop(bid=0.03, ask=0.05),
    )
    assert len(acts_maker) == 1
    assert isinstance(acts_maker[0], PlaceMakerBid)
    assert acts_maker[0].outcome == "Up"
    assert acts_maker[0].price == pytest.approx(0.96)
    assert acts_maker[0].size == pytest.approx(5.0)
    assert acts_maker[0].intent == OrderIntent.BUILD

    # Fine-tick test at >= 0.98: bid=0.980, ask=0.986 -> 0.981 (0.001 tick!)
    sm_fine = _make_sm(start_sec=start_sec, params=params)
    sm_fine.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 286):
        sm_fine.on_spot_tick(100_500.0, s * NS)
    acts_fine = sm_fine.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.980, ask=0.986),
        BookTop(bid=0.014, ask=0.020),
    )
    assert len(acts_fine) == 1
    assert isinstance(acts_fine[0], PlaceMakerBid)
    assert acts_fine[0].price == pytest.approx(0.981)

    # Anti-adverse-selection guard: never hang a 0.985 passive bid behind 0.99 best bid
    sm_behind = _make_sm(start_sec=start_sec, params=params)
    sm_behind.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 286):
        sm_behind.on_spot_tick(100_500.0, s * NS)
    acts_behind = sm_behind.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.99, ask=1.00),
        BookTop(bid=0.00, ask=0.01),
    )
    assert acts_behind == []


def test_ev_gated_taker_deducts_fee_and_respects_band() -> None:
    start_sec = 1_700_000_000
    params = TwapEndgameParams(
        min_z_score=3.5,
        basis_buffer_bps=6.0,
        basis_sigma_bps=3.0,
        min_entry_price=0.95,
        max_entry_price=0.985,
        allow_maker=False,
        allow_taker=True,
        min_taker_ev=0.015,
        taker_fee_theta=0.05,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sm = _make_sm(start_sec=start_sec, params=params)
    sm.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 286):
        sm.on_spot_tick(100_500.0, s * NS)
    est = sm.last_estimate
    assert est is not None

    # Ask at 0.985: p_true - 0.985 - fee < 0.015 -> blocked
    acts_high = sm.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.980, ask=0.985),
        BookTop(bid=0.015, ask=0.020),
    )
    assert acts_high == []

    # Ask at 0.94 (< min_entry_price 0.95): STRICTLY FORBIDDEN
    acts_low = sm.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.93, ask=0.94),
        BookTop(bid=0.06, ask=0.07),
    )
    assert acts_low == []

    # Ask at 0.96: p_true - 0.96 - fee >= 0.015 -> PlaceTakerBuy
    fee_96 = polymarket_taker_fee(1.0, 0.96, 0.05)
    assert est.p_true - 0.96 - fee_96 >= 0.015
    acts_ok = sm.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.95, ask=0.96),
        BookTop(bid=0.04, ask=0.05),
    )
    assert len(acts_ok) == 1
    assert isinstance(acts_ok[0], PlaceTakerBuy)
    assert acts_ok[0].outcome == "Up"
    assert acts_ok[0].shares == pytest.approx(5.0)
    assert acts_ok[0].max_price == pytest.approx(0.96)


def test_fast_cancel_on_spike_and_cutoff_and_single_shot() -> None:
    start_sec = 1_700_000_000
    params = TwapEndgameParams(
        min_z_score=3.5,
        cancel_z_score=2.5,
        basis_buffer_bps=6.0,
        basis_sigma_bps=3.0,
        cancel_cutoff_sec=2.0,
        allow_maker=True,
        allow_taker=False,
        order_size=5.0,
        max_net_shares=5.0,
    )
    sm = _make_sm(start_sec=start_sec, params=params)
    sm.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 271):
        sm.on_spot_tick(100_350.0, s * NS)

    # Submit maker order at tau=30s
    acts = sm.on_book_update(
        (start_sec + 270) * NS,
        BookTop(bid=0.95, ask=0.97),
        BookTop(bid=0.03, ask=0.05),
    )
    assert len(acts) == 1 and isinstance(acts[0], PlaceMakerBid)
    sm.on_order_acked(
        "CID-1", "Up", acts[0].price, acts[0].size, OrderIntent.BUILD, (start_sec + 270) * NS
    )
    sm.on_order_venue_accepted("CID-1", (start_sec + 271) * NS)

    # Sudden adverse spot spike collapses expected_twap -> IMMEDIATE CancelOrder("twap_z_drop")
    cancel_acts = sm.on_spot_tick(99_700.0, (start_sec + 272) * NS)
    assert cancel_acts == [CancelOrder(client_order_id="CID-1", reason="twap_z_drop")]
    assert sm.cancels_by_reason["twap_z_drop"] == 1
    sm.on_order_canceled("CID-1")
    assert sm.active_order is None

    # Test cutoff cancel at tau <= 2.0s
    sm2 = _make_sm(start_sec=start_sec, params=params)
    sm2.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 291):
        sm2.on_spot_tick(100_400.0, s * NS)
    acts2 = sm2.on_book_update(
        (start_sec + 290) * NS,
        BookTop(bid=0.95, ask=0.97),
        BookTop(bid=0.03, ask=0.05),
    )
    assert len(acts2) == 1 and isinstance(acts2[0], PlaceMakerBid)
    sm2.on_order_acked(
        "CID-2", "Up", acts2[0].price, acts2[0].size, OrderIntent.BUILD, (start_sec + 290) * NS
    )
    cutoff_acts = sm2.on_timer((start_sec + 298) * NS)
    assert cutoff_acts == [CancelOrder(client_order_id="CID-2", reason="endgame_cutoff")]
    sm2.on_order_canceled("CID-2")

    # Test single-shot fill -> never re-enters, pure hold, clean accounting
    sm3 = _make_sm(start_sec=start_sec, params=params)
    sm3.set_spot_open(100_000.0, clean=True)
    for s in range(start_sec + 240, start_sec + 281):
        sm3.on_spot_tick(100_400.0, s * NS)
    acts3 = sm3.on_book_update(
        (start_sec + 280) * NS,
        BookTop(bid=0.95, ask=0.97),
        BookTop(bid=0.03, ask=0.05),
    )
    assert len(acts3) == 1 and isinstance(acts3[0], PlaceMakerBid)
    sm3.on_order_acked(
        "CID-3", "Up", acts3[0].price, acts3[0].size, OrderIntent.BUILD, (start_sec + 280) * NS
    )
    sm3.on_fill("Up", 5.0, 0.96, False, (start_sec + 281) * NS, fee=0.0, client_order_id="CID-3")
    assert sm3.up_shares == pytest.approx(5.0)
    assert sm3.dominant_side == "Up"
    assert sm3.dominant_vwap == pytest.approx(0.96)
    assert sm3.sizing_frozen is True
    assert sm3.maker_fills == 1
    assert sm3.active_order is None
    assert sm3.open_inventory_value_usdc() > 4.5
    # Subsequent book update must NOT place any new order or TP lock
    acts_after = sm3.on_book_update(
        (start_sec + 285) * NS,
        BookTop(bid=0.97, ask=0.98),
        BookTop(bid=0.02, ask=0.03),
    )
    assert acts_after == []
    assert sm3.check_merge((start_sec + 285) * NS) is None
    # Expiry sets phase EXPIRED
    sm3.on_timer((start_sec + 300) * NS)
    assert sm3.phase == WindowPhase.EXPIRED
    snap = sm3.pricing_snapshot()
    metrics = sm3.get_metrics()
    assert snap["up_shares"] == pytest.approx(5.0)
    assert metrics["maker_fills"] == 1


@pytest.mark.parametrize(
    ("rel_path", "expected_interval"),
    [
        ("config/research/btc_5m_twap_endgame_live.json", 5),
        ("config/research/btc_15m_twap_endgame_live.json", 15),
    ],
)
def test_live_research_configs_validate_strictly(rel_path: str, expected_interval: int) -> None:
    raw = json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    assert raw["strategy_type"] == "twap_endgame"
    assert raw["interval_mins"] == expected_interval
    params = TwapEndgameParams(**raw["twap_endgame"])
    assert params.interval_mins == expected_interval
    assert params.min_entry_price >= 0.95
    assert params.max_entry_price <= 0.985
    assert params.order_size == pytest.approx(5.0)
    assert params.max_net_shares == pytest.approx(5.0)
    assert params.basis_buffer_bps >= 5.0
    assert params.min_sigma_1m_bps >= 10.0
    assert params.vol_safety_mult >= 1.25
