from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture(autouse=True)
def research_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))


def test_public_order_amount_is_not_fill_size():
    from almach_orders import EXCHANGE, WALLET, parse

    words = [0] * 40
    words[:4] = [224, 20 * 32, 36 * 32, 38 * 32]
    words[20:22] = [1, 32]
    words[23] = int(WALLET, 16)
    words[25:28] = [333, 262500000, 750000000]
    words[33] = 384
    words[36:] = [1, 1803846, 1, 0]
    h = "d" * 64
    tx = dict(
        hash="0x" + h,
        to=EXCHANGE,
        blockHash="0x01",
        input="0x0fb25ba4" + "".join(f"{x:064x}" for x in words),
    )
    (x,) = parse(tx, h)
    assert x["qty"] == 750 and x["limit"] == 0.35 and x["paid"] == 1803846
    assert not x["taker"] and x["token"] == "333"
    with pytest.raises(ValueError):
        parse(dict(tx, to="0x00"), h)
    with pytest.raises(ValueError):
        parse(dict(tx, input=tx["input"][:70]), h)


def test_same_terms_multiple_transactions_count_once():
    from almach_size import orders

    terms = dict(
        order="key", qty=500, paid=1500000, fee=0, token="token", limit=0.3, taker=False, stamp=0
    )
    fill = dict(qty=5, side="Up", cost=1.5, taker=False)
    row = dict(
        s=0,
        winner="Up",
        fills=[dict(fill, tx="a", elapsed=1, price=0.3), dict(fill, tx="b", elapsed=2, price=0.3)],
    )
    txs = {"a": [terms], "b": [terms]}
    tokens = {(0, "Up"): "token"}
    (x,) = orders(row, txs, tokens)
    assert x["n"] == 2 and x["ordered"] == 500 and x["filled"] == 10 and x["net"] == 7
    assert orders(row, {"a": [terms]}, tokens) is None
    assert orders(row, txs, {(0, "Up"): "different"}) is None


def test_queue_ignores_early_late_wrong_side_and_prior_volume():
    from almach_queue import match

    book = BookTop(0.62, 0.63, 10, 50)
    tape = [
        (500, 1, 0.61, 100),
        (600, 0, 0.61, 100),
        (750, 1, 0.62, 9),
        (1000, 1, 0.62, 2),
        (1300, 1, 0.61, 2),
        (2500, 1, 0.60, 100),
    ]
    assert match(tape, book, 1, 0.62, 500, False)[0] == [(1000, 1, False), (1300, 2, True)]
    assert match(tape, book, 1, 0.62, 500, True)[0] == [(1300, 2, True)]
    assert match(tape, book, 1, 0.63, 500, False) == ([], "crossed")
    assert match(tape, None, 1, 0.62, 500, False) == ([], "unavailable")


def test_only_l1_known_at_decision_can_enter():
    from paper_forward import Tape

    t = Tape(0, {"Up": "u", "Down": "d"})
    e = dict(
        event_type="book",
        asset_id="u",
        timestamp="1000",
        bids=[dict(price=".60", size="10")],
        asks=[dict(price=".61", size="12")],
    )
    t.push(1001, e)
    assert not t.at("Up", 10)[0].ask
    assert t.at("Up", 11)[0].ask == 0.61
    assert not t.at("Up", 26)[0].ask
    t.push(2700, dict(e, timestamp="2800"))
    assert not t.at("Up", 27)[0].ask


def test_public_trial_minimum_depth_and_settlement():
    from almach_signal import Intent
    from paper_forward import Tape, settle, simulate

    t = Tape(0, {"Up": "u", "Down": "d"})
    intent = Intent(123, False, 0.60, 0.70, -3)
    for i, q in enumerate([10, 1, 5], 133):
        t.events["Down"][i] = (i * 100, i * 100, BookTop(0.58, 0.59, 10, q), None)
    normal = simulate(t, intent, 1000, False)
    assert normal["cost"] == pytest.approx(1.02)
    strict = simulate(t, intent, 1000, True)
    assert strict["qty"] == 1 and strict["cost"] == pytest.approx(0.612)
    t.events["Down"][134] = (13400, 13400, BookTop(0.60, 0.61, 10, 4), None)
    assert simulate(t, intent, 1000, True)["qty"] == 0
    row = dict(s=0, intent=dict(up=False), condition="c", fills={"key": strict})
    m = dict(
        slug="btc-updown-5m-0",
        conditionId="c",
        closed=True,
        outcomes='["Up","Down"]',
        outcomePrices='["0","1"]',
    )
    with pytest.raises(ValueError):
        settle(row, dict(m, closed=False))
    with pytest.raises(ValueError):
        settle(row, dict(m, conditionId="d"))
    settle(row, m)
    assert row["winner"] == "Down" and strict["net"] == pytest.approx(0.388)


def test_paper_summary_does_not_book_pending_or_gaps():
    from paper_forward_report import summarize

    pending = dict(s=0, status="observed", intent=None, counts={"move": 258})
    gap = dict(s=300, status="gap")
    summary = summarize([pending, gap], 905, 0)
    assert summary["missing"] == 1 and summary["gaps"] == 1
    assert summary["pending"] == 1 and summary["settled"] == 0
    assert not summary["ready_for_review"]
    with pytest.raises(ValueError):
        summarize([pending, pending], 905, 0)


def test_late_sizing_only_uses_the_observable_decision_clock():
    from almach_queue import clip, match

    assert [clip("late5", tick) for tick in (1793, 1803, 2493, 2503)] == [25, 5, 5, 25]
    assert clip("flat25", 1803) == 25 and clip("one", 1203) == 5
    prints = [(1200, 1, 0.5, 8), (1500, 1, 0.51, 30)]
    book = BookTop(0.51, 0.52, 10, 5)
    for cap in (5, 25):
        fills, _ = match(prints, book, 1, 0.51, 1000, False, cap)
        assert sum(q for _, q, _ in fills) == cap
