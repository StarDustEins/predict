import json

import pytest
from scripts.replay_rgmm5_paper import arrive, variants
from scripts.run_rgmm5_edge_paper import MANIFEST, STRATEGY, build

from poly_mm.har_mr_1h import Closed1mBar, HarMr1hTracker
from poly_mm.pricing import SpotTwapTracker
from poly_mm.regime_mm import RegimeAdaptiveMMParams, RegimeAdaptiveMMStateMachine
from poly_mm.state_machine import BookTop, OrderIntent, PlaceTakerBuy

NS = 10**9
START = 1_797_070_500
AT = (START + 160) * NS
UP = BookTop(0.50, 0.51, 50, 50)
DOWN = BookTop(0.49, 0.50, 50, 50)


def machine(coverage=60, warm=True, **overrides):
    tracker = HarMr1hTracker()
    if warm:
        tracker.seed_closed_1m_bars(
            [
                Closed1mBar((START - 60 * i) * 1000, 50000, 50001, 49999, 50000)
                for i in range(70, 0, -1)
            ]
        )
    twap = SpotTwapTracker(window_sec=90)
    for i in range(coverage + 1):
        twap.update(50000, (START + i - coverage) * 1000)
    params = RegimeAdaptiveMMParams.model_validate(variants()["buffer"].model_dump() | overrides)
    m = RegimeAdaptiveMMStateMachine(
        "edge", START * NS, (START + 300) * NS, params, tracker=tracker, twap_tracker=twap
    )
    m.on_spot_tick(50000, START * NS)
    m.on_spot_tick(50012, AT)
    return m


def test_new_paper_matches_replayed_parameters_and_leaves_original_opted_out():
    data = json.loads((MANIFEST.parent / "btc_5m_regime_mm_edge_paper.json").read_text())
    assert variants()["buffer"] == RegimeAdaptiveMMParams.model_validate(data["regime_mm"])
    default = variants()["original"]
    assert default.preopen_enabled and not default.chop_only
    assert default.min_open_twap_sec == default.settlement_basis_bps == 0
    assert default.chop_min_price == 0.45


def test_edge_requires_measured_anchor_even_if_an_open_is_available():
    m = machine(coverage=54)
    m.set_spot_open(50000)
    assert not m.on_book_update(AT, UP, DOWN)
    assert m.blocked_by_reason["open_twap_incomplete"] == 1
    (action,) = machine(coverage=55).on_book_update(AT, UP, DOWN)
    assert isinstance(action, PlaceTakerBuy)
    assert action.shares == 5 and action.outcome == "Up" and action.intent == OrderIntent.BUILD


def test_edge_rejects_cold_trend_cheap_and_expired_entries():
    for m in (machine(warm=False), machine(min_trend_rv_bps=0.0, min_trend_vr=0.0)):
        assert not m.on_book_update(AT, UP, DOWN)
        assert m.blocked_by_reason["chop_only"] == 1
    m = machine()
    assert not m.on_book_update(AT, BookTop(0.48, 0.49, 50, 50), BookTop(0.51, 0.52, 50, 50))
    assert not m.on_book_update((START + 265) * NS, UP, DOWN)
    assert m.blocked_by_reason["entry_cutoff"] == 1


def test_basis_discount_reduces_confidence():
    a = machine(settlement_basis_bps=0.0)
    b = machine()
    for obj in (a, b):
        obj.on_book_update(AT, UP, DOWN)
    assert 0.5 < b.last_p_twap_bs_up < a.last_p_twap_bs_up


@pytest.mark.parametrize(
    "bad",
    [dict(min_open_twap_sec=61), dict(preopen_enabled=True), dict(chop_allow_extreme_ev=False)],
)
def test_incompatible_settings_fail_closed(bad):
    with pytest.raises(ValueError):
        machine(**bad)


def test_paper_launcher_cannot_start_live(tmp_path):
    spec = json.loads(MANIFEST.read_text())
    spec["strategies"][0]["config"] = str(MANIFEST.parent / spec["strategies"][0]["config"])
    spec["mode"] = spec["strategies"][0]["mode"] = "live"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        build(path, dry_run=True)


def test_sandbox_has_no_live_client():
    rt = build(dry_run=True)
    try:
        assert rt.mode == "paper" and rt.base_latency_ms == 400 and not rt.include_exec_client
        assert rt.backend_label == "SandboxExecutionClient" and rt.worker is None
        assert rt.credentials.private_key is None
        assert str(rt.strategies[0].strategy_id) == STRATEGY
    finally:
        rt.close()


def test_replay_rejects_missed_price_and_caps_depth():
    order = PlaceTakerBuy("Up", 5, 0.52, OrderIntent.BUILD)
    assert arrive(order, None) is None
    assert arrive(order, (BookTop(0.52, 0.53, 50, 50), DOWN)) is None
    assert arrive(order, (BookTop(0.50, 0.51, 50, 2), DOWN)) == (0.51, 2)


def turn_machine(*, elapsed=180, gap=None, strong=0, side="Up"):
    m = machine(chop_turn_min_price=0.45)
    now = (START + elapsed) * NS
    for i in range(10):
        if i == gap:
            continue
        at = now - (10 - i) * NS
        m.on_spot_tick(50000, at)
        prev = BookTop(0.49, 0.50, 60 if i < strong else 30, 50)
        other = BookTop(0.50, 0.51, 50, 30)
        pair = (prev, other) if side == "Up" else (other, prev)
        assert not m.on_book_update(at, *pair)
    m.on_spot_tick(50012 if side == "Up" else 49988, now)
    return m, now


@pytest.mark.parametrize("side", ["Up", "Down"])
def test_discount_requires_new_bid_strength_and_last_two_minutes(side):
    m, now = turn_machine(side=side, strong=5)
    buy = BookTop(0.48, 0.49, 80, 50)
    other = BookTop(0.51, 0.52, 50, 80)
    pair = (buy, other) if side == "Up" else (other, buy)
    (order,) = m.on_book_update(now, *pair)
    assert order.outcome == side and order.shares == 5
    early, ts = turn_machine(side=side, elapsed=179)
    assert not early.on_book_update(ts, *pair)


@pytest.mark.parametrize("options", [dict(gap=3), dict(strong=6)])
def test_turn_requires_contiguous_history_and_a_change(options):
    m, now = turn_machine(**options)
    for i in range(15):
        assert not m.on_book_update(
            now + i, BookTop(0.48, 0.49, 80, 50), BookTop(0.51, 0.52, 50, 80)
        )
    assert m.blocked_by_reason["depth_turn_unconfirmed"] == 15


def test_ask_withdrawal_alone_does_not_qualify():
    m, now = turn_machine()
    assert not m.on_book_update(now, BookTop(0.48, 0.49, 30, 10), BookTop(0.51, 0.52, 10, 30))
    assert m.blocked_by_reason["depth_turn_unconfirmed"] == 1
    assert machine(chop_turn_min_price=0.45).on_book_update(AT, UP, DOWN)


def test_turn_manifest_is_isolated():
    from scripts.run_rgmm5_edge_paper import TURN_MANIFEST

    with pytest.raises(ValueError):
        build(TURN_MANIFEST, dry_run=True)
    rt = build(TURN_MANIFEST, dry_run=True, turn=True)
    try:
        assert rt.mode == "paper" and not rt.include_exec_client
    finally:
        rt.close()


def test_turn_rejects_missing_depth_and_invalid_floor():
    with pytest.raises(ValueError):
        machine(chop_min_price=0.48, chop_turn_min_price=0.45)
    m, now = turn_machine()
    other = BookTop(0.51, 0.52, 50, 80)
    for size in (0.0, float("nan"), float("inf")):
        assert not m.on_book_update(now, BookTop(0.48, 0.49, 80, size), other)
    assert not m.on_book_update(now, BookTop(0.43, 0.44, 80, 50), BookTop(0.56, 0.57, 50, 80))
