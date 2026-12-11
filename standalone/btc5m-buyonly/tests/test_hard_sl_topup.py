"""Hard-SL confirmation + latched top-up tests (standalone WindowStateMachine)."""

from __future__ import annotations

from pathlib import Path

from btc5m_buyonly.config import load_params
from btc5m_buyonly.state_machine import (
    BookTop,
    OrderIntent,
    PlaceTakerBuy,
    WindowStateMachine,
)

NS = 1_000_000_000
CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "btc_5m_dec6am_v42_clean_ab.json"
)


def _make_machine(**overrides):
    params = load_params(CONFIG_PATH)
    if overrides:
        params = params.model_copy(update=overrides)
    start = 1_765_000_200 * NS  # aligned to 300s
    sm = WindowStateMachine("0xtest_hardsl", start, start + 300 * NS, params)
    # Pre-open TWAP warmup so spot_open anchors near 98,000.
    for sec in range(-60, 0, 5):
        sm.on_spot_tick(98_000.0, start + sec * NS)
    t100 = start + 100 * NS
    sm.on_spot_tick(97_900.0, t100)
    # Seed a Down BUILD inventory 5 shares @ 0.65.
    sm.on_fill(
        "Down", 5.0, 0.65, False, t100, fee=0.0, intent=OrderIntent.BUILD
    )
    return sm, start


def _step(sm, start, t_rel, spot, up_ask):
    ts = start + t_rel * NS
    sm.on_spot_tick(spot, ts)
    up = BookTop(bid=up_ask - 0.01, ask=up_ask, bid_size=100.0, ask_size=100.0)
    dn = BookTop(bid=0.10, ask=0.11, bid_size=100.0, ask_size=100.0)
    return ts, sm.on_book_update(ts, up, dn)


def _hard_fires(actions):
    return [
        a
        for a in actions
        if isinstance(a, PlaceTakerBuy) and a.intent == OrderIntent.HARD_SL
    ]


def test_hard_sl_confirm_delays_fire_then_topup_refires_after_partial():
    sm, start = _make_machine(hard_sl_confirm_sec=3.0, hard_sl_topup_enabled=True)

    # Conditions true at t=110 (spot +30bp vs open, opp ask 0.80): not yet confirmed.
    _, acts = _step(sm, start, 110, 98_300.0, 0.80)
    assert _hard_fires(acts) == []
    _, acts = _step(sm, start, 112, 98_300.0, 0.80)
    assert _hard_fires(acts) == []

    # t=114: sustained >= 3s -> fires for the full 5 net shares.
    ts_fire, acts = _step(sm, start, 114, 98_300.0, 0.80)
    fires = _hard_fires(acts)
    assert len(fires) == 1
    assert abs(fires[0].shares - 5.0) < 1e-9

    # Simulate a partial FAK fill (2 of 5 shares), order closed with residual.
    sm.on_taker_submitted("ord1", ts_fire, shares=5.0)
    sm.on_fill(
        "Up",
        2.0,
        0.80,
        True,
        ts_fire + NS // 2,
        fee=0.01,
        client_order_id="ord1",
        intent=OrderIntent.HARD_SL,
        order_closed=True,
    )

    # t=118: trigger conditions relaxed (ask 0.65 < 0.72, fair lower) but the
    # latched top-up must still flatten the residual ~3 shares.
    _, acts = _step(sm, start, 118, 98_050.0, 0.65)
    fires = _hard_fires(acts)
    assert len(fires) == 1
    assert abs(fires[0].shares - 3.0) < 1e-6
    # Retry widens the slip cap by one step (+0.02 over base 0.03 on ask 0.65).
    assert fires[0].max_price >= 0.69


def test_hard_sl_legacy_behavior_when_confirm_and_topup_disabled():
    sm, start = _make_machine(hard_sl_confirm_sec=0.0, hard_sl_topup_enabled=False)

    # No confirmation delay: fires immediately at t=110.
    ts_fire, acts = _step(sm, start, 110, 98_300.0, 0.80)
    fires = _hard_fires(acts)
    assert len(fires) == 1

    sm.on_taker_submitted("ord1", ts_fire, shares=5.0)
    sm.on_fill(
        "Up",
        2.0,
        0.80,
        True,
        ts_fire + NS // 2,
        fee=0.01,
        client_order_id="ord1",
        intent=OrderIntent.HARD_SL,
        order_closed=True,
    )

    # Conditions relaxed and top-up disabled: no refire.
    _, acts = _step(sm, start, 118, 98_050.0, 0.65)
    assert _hard_fires(acts) == []
