import json
from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import OrderIntent, PlaceMakerBid, PlaceTakerBuy
from btc5m_buyonly.trial import BUDGET, NS, Trial

BUILD = PlaceTakerBuy("Up", 5, 0.82, OrderIntent.BUILD)
STOP = PlaceTakerBuy("Down", 5, 0.99, OrderIntent.HARD_SL)


def test_trial_reservation_survives_timeout_rejection_and_restart(tmp_path):
    t = Trial(tmp_path, 100 * NS, 0)
    assert t.reserve(BUILD, "a", "cond", NS, 100, {})
    assert not t.reserve(BUILD, "b", "cond2", 2 * NS, 100, {})
    t.poll(3 * NS)
    assert t.halted and "a" in t.pending
    t.terminal("a", 4 * NS, "rejected")
    assert not t.reserve(BUILD, "b", "cond2", 5 * NS, 100, {})
    assert not t.reserve(STOP, "b", "cond", 5 * NS, 100, {})
    with pytest.raises(RuntimeError):
        Trial(tmp_path, 500 * NS, 0)


def test_trial_durable_reservation_is_exclusive(tmp_path):
    a = Trial(tmp_path, 100 * NS, 0)
    b = Trial(tmp_path, 100 * NS, 0)
    assert a.reserve(BUILD, "a", "cond", NS, 100, {})
    assert not b.reserve(BUILD, "b", "cond", NS, 100, {})
    assert json.loads((tmp_path / "BUILD.json").read_text())["cid"] == "a"


def test_trial_timeout_preserves_one_capped_protection_only(tmp_path):
    t = Trial(tmp_path, 3 * NS, 0)
    assert t.reserve(BUILD, "a", "cond", NS, 100, {})
    assert t.fill("a", "trade", 5.12, 0.80, 0.041, 4 * NS, 3 * NS)
    assert not t.fill("a", "trade", 5.12, 0.80, 0.041, 4 * NS, 3 * NS)
    assert not t.limit(STOP, "cond", 4 * NS, 100)
    t.terminal("a", 4 * NS, "filled")
    assert t.halted and not t.limit(STOP, "wrong", 4 * NS, 100)
    hedge = t.limit(STOP, "cond", 5 * NS, 100)
    assert hedge.shares == 5 and hedge.max_price < 0.99
    assert t.actual_cost + hedge.max_price * 5 * 1.05 + 0.002 <= BUDGET
    assert not t.reserve(STOP, "b", "cond", 6 * NS, 100, {})
    assert t.reserve(hedge, "b", "cond", 6 * NS, 100, {})
    t.terminal("b", 7 * NS, "expired")
    assert not t.reserve(hedge, "c", "cond", 8 * NS, 100, {})
    assert not t.limit(BUILD, "cond", 8 * NS, 100)


@pytest.mark.parametrize("free", [None, 9.19, float("nan")])
def test_no_funds_no_build(tmp_path, free):
    t = Trial(tmp_path, 5 * NS, 0)
    assert not t.limit(BUILD, "c", NS, free)
    assert t.halted


def test_trial_rejects_maker_wrong_ticket_expired_or_partial(tmp_path):
    t = Trial(tmp_path, 5 * NS, 0)
    assert not t.limit(PlaceMakerBid("Up", 0.65, 5, OrderIntent.BUILD), "c", NS, 10)
    assert t.reserve(BUILD, "a", "c", NS, 100, {})
    assert t.fill("a", "one", 4.99, 0.8, 0.04, 2 * NS, NS)
    t.terminal("a", 2 * NS, "canceled")
    assert not t.limit(STOP, "c", 3 * NS, 100)
    other = Trial(tmp_path / "new", 5 * NS, 0)
    assert not other.limit(BUILD, "c", 5 * NS, 100)
    assert other.halted


def test_late_size_revision_and_duplicate_report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from live_probe import parse

    def line(t, msg):
        return f"2026-12-12T02:31:{t:02d}.000000000Z POLY-MM-BTC5M [EVT] {msg}"

    fill = line(
        4,
        "OrderFilled(client_order_id=O-1, trade_id=tx, last_qty=4.99, last_px=0.60, "
        "commission=0, liquidity_side=MAKER, ts_event=1000000000)",
    )
    rows, fills = parse(
        [
            line(
                1,
                "OrderInitialized(client_order_id=O-1, instrument_id=abc-1, side=BUY, tags=BUILD, "
                "time_in_force=GTC, quantity=5, price=0.60)",
            ),
            line(1, "SubmitOrder(client_order_id=O-1)"),
            line(2, "Queued pre-accept cancel cid=O-1 reason=overpriced_vs_fair"),
            line(3, "CancelOrder(client_order_id=O-1)"),
            fill,
            fill,
            line(9, "OrderUpdated(client_order_id=O-1, quantity=4.99)"),
        ]
    )
    assert len(fills) == 1 and rows[0]["parts"] == 1
    assert rows[0]["status"] == "ClosedByRevisedQty"
    assert rows[0]["submit_to_terminal_ms"] == 8000
    assert rows[0]["submit_to_first_fill_ms"] == 3000
    assert rows[0]["after_cancel_send"] == 4.99


def test_holdings_require_all_zero_value_conditions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from live_account import active

    p = dict(
        slug="btc-updown-5m-100",
        current_size=4.99025,
        current_price=0,
        current_value=0,
        redeemable=True,
    )
    assert not active(p)
    assert active(dict(p, current_price=0.01))
    assert active(dict(p, current_value=0.01))
    assert active(dict(p, redeemable=False))
    assert active(dict(p, slug="btc-updown-5m-9999999999"))


def test_private_user_messages_save_only_trial_fields(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from user_tape import filter_event

    item = dict(
        market="cond",
        event_type="trade",
        id="trade-secret",
        owner="owner-secret",
        maker_orders=[dict(matched_amount=1, price=0.5, owner="sensitive")],
        taker_order_id="venue-secret",
        match_time=101,
        timestamp=101998,
    )
    assert filter_event(item, "other", 200) is None
    r = filter_event(item, "cond", 200)
    assert r["match_time"] == 101 and r["timestamp"] == 101998 and r["received_ns"] == 200
    assert r["levels"] == [dict(amount=1, px=0.5)]
    assert "secret" not in json.dumps(r) and "sensitive" not in json.dumps(r)
