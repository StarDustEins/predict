from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import almach_inventory
    import almach_quotes
    import almach_response
    import almach_ticks

    return almach_inventory, almach_quotes, almach_response, almach_ticks


def leg(t, side, q, p):
    return dict(elapsed=t, side=side, qty=q, price=p, cost=q * p, taker=False)


def test_flip_only_counts_excess(study):
    inv = study[0]
    row = dict(
        s=0,
        winner="Down",
        fills=[leg(1, "Up", 5, 0.60), leg(2, "Up", 5, 0.70), leg(4, "Down", 13, 0.2)],
    )
    steps = list(inv.actions(row))
    assert [x["kind"] for x in steps] == ["initial", "add_up", "lock", "flip"]
    assert [x["qty"] for x in steps] == [5, 5, 10, 3]
    assert inv.analyze([row])["all"]["net"] == pytest.approx(3.9)


def test_tied_seconds_are_not_signals(study):
    row = dict(
        s=0,
        winner="Down",
        fills=[leg(1, "Up", 7, 0.60), leg(1, "Down", 4, 0.35), leg(4, "Down", 1, 0.3)],
    )
    assert [x["kind"] for x in study[0].actions(row)] == ["ambiguous", "ambiguous", "unpriced"]


def tape():
    up = BookTop(0.59, 0.60, 10, 10)
    dn = BookTop(0.40, 0.41, 10, 10)
    return [(i, 100.0 if i % 10 == 0 else None, 100.0, up, dn) for i in range(3000)]


def test_ioc_decision_and_arrival_separate(study):
    sim = study[2]
    rows = tape()
    model = [(0.70, 3.0, 2.0, 0.0)] * 300
    assert list(sim.intents(rows, model))[0] == ("fav", 121, 1, 0.60)
    assert len([x for x in sim.intents(rows, model) if x[0] == "fav"]) == 1
    rows[126] = (*rows[126][:3], BookTop(0.61, 0.62, 10, 10), rows[126][4])
    assert sim.take(rows, 121, 1, 0.60, 5) == (0.0, 0.0)
    rows[126] = (*rows[126][:3], BookTop(0.59, 0.6, 10, 0.5), rows[126][4])
    assert sim.take(rows, 121, 1, 0.60, 5) == pytest.approx((0.5, 0.306))
    assert list(sim.intents(rows, model))[0] == ("fav", 121, 1, 0.60)


def test_future_has_no_effect_on_signal(study):
    ticks = study[3]
    rows = tape()
    warm = [(i, 100.0) for i in range(900)]
    a = ticks.values((0, None, "Up", rows, warm), 0.9)
    rows[130] = (130, 200.0, *rows[130][2:])
    b = ticks.values((0, None, "Down", rows, warm), 0.9)
    assert a[:14] == b[:14]
    assert a[14] != b[14]


def test_print_requires_strict_trade_through(study):
    sim = study[1]
    prints = {6: [(1, 0.58, 20), (0, 0.57, 10), (1, 0.57, 1.4)], 25: [(1, 0.56, 100)]}
    assert sim.fill(tape(), prints, (0, 1, 58), "prints") == 1.4
