"""Fair-breach cancel confirmation tests (spot_shock_pre_submit_guard aside)."""

from __future__ import annotations

from pathlib import Path

from btc5m_buyonly.config import load_params
from btc5m_buyonly.state_machine import (
    BookTop,
    CancelOrder,
    PlaceMakerBid,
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
    base = {
        # Isolate the fair-breach path from the shock-cancel path: breach
        # ticks are spaced >1.5s from the placement tick so the 500/1500ms
        # shock buffers have drained and cannot pre-empt the breach check.
        "spot_shock_pre_submit_guard": False,
        "fair_breach_confirm_sec": 0.5,
        # Flat warmup would collapse realized vol to the floor and distort
        # fair probs; raise the floor so TWAP-BS behaves as in production.
        "min_sigma_1m_bps": 20.0,
    }
    base.update(overrides)
    params = params.model_copy(update=base)
    start = 1_765_000_200 * NS
    sm = WindowStateMachine("0xtest_fairbreach", start, start + 300 * NS, params)
    for sec in range(-60, 0, 5):
        sm.on_spot_tick(98_000.0, start + sec * NS)
    return sm, start


def _place_up_bid(sm, start, t_rel=70, spot=98_200.0, bid=0.65, ask=0.66):
    """Drive one book update that should place (and ack) an Up maker bid @bid."""
    ts = start + t_rel * NS
    sm.on_spot_tick(spot, ts)
    up = BookTop(bid=bid, ask=ask, bid_size=100.0, ask_size=100.0)
    dn = BookTop(bid=0.34, ask=0.35, bid_size=100.0, ask_size=100.0)
    acts = sm.on_book_update(ts, up, dn)
    bids = [a for a in acts if isinstance(a, PlaceMakerBid)]
    assert len(bids) == 1 and bids[0].outcome == "Up", acts
    cid = "ord-test-1"
    sm.on_order_acked(cid, "Up", bids[0].price, bids[0].size, bids[0].intent, ts)
    return cid


def _cancels(actions):
    return [a for a in actions if isinstance(a, CancelOrder)]


def test_fast_path_fair_breach_requires_confirmation():
    sm, start = _make_machine()
    _place_up_bid(sm, start)

    # Spot fades to +5bp vs open: p_up ~0.57 < order 0.65 - buffer 0.00 -> breach.
    # t=74 keeps a >3s gap from placement so the 3s shock buffer has drained.
    t1 = start + 74 * NS
    sm.on_spot_tick(98_050.0, t1)
    assert sm._fair_breach_since_ns == t1
    # Still breaching after 300ms (< 500ms confirm): no cancel yet.
    acts = sm.on_spot_tick(98_050.0, t1 + 300_000_000)
    assert _cancels(acts) == []
    # Breach sustained >= 500ms: cancel fires.
    acts = sm.on_spot_tick(98_050.0, t1 + 600_000_000)
    cancels = _cancels(acts)
    assert len(cancels) == 1 and cancels[0].reason == "fair_value_breach"


def test_fast_path_fair_breach_legacy_immediate_when_confirm_zero():
    sm, start = _make_machine(fair_breach_confirm_sec=0.0)
    _place_up_bid(sm, start)
    t1 = start + 74 * NS
    acts = sm.on_spot_tick(98_050.0, t1)
    cancels = _cancels(acts)
    assert len(cancels) == 1 and cancels[0].reason == "fair_value_breach"


def test_book_path_peg_breach_confirmation_keeps_resting_order():
    sm, start = _make_machine()
    _place_up_bid(sm, start)

    # Market bid jumps to 0.75 while fair cap stays ~0.71: first tick must
    # NOT cancel the resting order (unconfirmed), sustained tick must.
    def book_step(t_rel):
        ts = start + int(t_rel * NS)
        sm.on_spot_tick(98_200.0, ts)
        up = BookTop(bid=0.75, ask=0.76, bid_size=100.0, ask_size=100.0)
        dn = BookTop(bid=0.24, ask=0.25, bid_size=100.0, ask_size=100.0)
        return sm.on_book_update(ts, up, dn)

    acts = book_step(73)
    assert _cancels(acts) == []
    assert sm.active_order is not None

    acts = book_step(73.6)
    cancels = _cancels(acts)
    assert len(cancels) == 1 and cancels[0].reason == "overpriced_vs_fair"
