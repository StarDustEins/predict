import gzip
import json
from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture(autouse=True)
def research_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))


def test_independent_hours():
    from forward_sample import hours

    stamps = hours()
    assert len(stamps) == len(set(stamps)) == 42
    assert len({s.date() for s in stamps}) == 14


def test_frozen_signal_sees_only_closed_seconds():
    from almach_paths import sequence
    from almach_signal import Context

    with pytest.raises(ValueError):
        Context.at_open([100.0] * 900)
    with pytest.raises(ValueError):
        Context.at_open([100.0] * 901).fair([100.0] * 14, 12.1)
    warm = [(t, 100.0) for t in range(900)]
    up = BookTop(0.59, 0.60, 12, 12)
    dn = BookTop(0.40, 0.41, 12, 12)
    rows = [(i, 100.0 if i < 120 else 101.0, 0, up, dn) for i in range(3000)]
    signal = next(sequence(rows, warm, 1, 0))
    assert signal.tick == 121 and signal.up
    rows[122:] = [(i, 30.0, 0, dn, up) for i in range(122, 3000)]
    assert next(sequence(rows, warm, 1, 0)) == signal


def test_first_partial_blocks_all_second_legs():
    from almach_paths import branches
    from almach_signal import Intent

    sig = [Intent(121, True, 0.6, 0.8, 3), Intent(221, False, 0.60, 0.75, -2)]
    b = BookTop(0.59, 0.60, 30, 30)
    rows = [(0, 0, 0, b, b)] * 300
    paths = branches(rows, sig, 5)
    assert paths["cover"][1][1] == 5
    assert paths["reverse"][1][1] == 10
    assert len(paths["single"]) == 1
    for size in (0, 4.99):
        rows[126] = (0, 0, 0, BookTop(0.59, 0.6, 30, size), b)
        assert all(len(v) == 1 for v in branches(rows, sig, 5).values())


def test_market_feed_cannot_see_undelivered_quote():
    from shadow_audit import timeline

    b = BookTop(0.59, 0.6, 10, 10)
    rows = [(1500, 1000, b)]
    assert not timeline(rows, 0)(1200)[0].ask
    assert timeline(rows, 1)(1200) == (b, 200)
    assert timeline(rows, 0)(1500) == (b, 500)
    assert not timeline(rows, 0)(2501)[0].ask


def test_warmup_uses_earliest_actual_observation(tmp_path):
    from shadow_audit import spot_data

    bars = [[0, 0, 0, 0, 100, 0, 999], [0, 0, 0, 0, 999, 0, 1999]]
    (tmp_path / "warm.json").write_text(json.dumps(dict(received=3100, bars=bars)))
    with gzip.open(tmp_path / "spot.jsonl.gz", "wt") as out:
        out.write(json.dumps([1200, dict(k=dict(T=999, x=True, i="1s", c=99))]) + "\n")
    assert spot_data(tmp_path) == ({1: (1200, 99.0)}, [200])


def test_trace_uses_older_side_and_rounds_conservatively():
    from almach_trace import first

    up = BookTop(0.40, 0.41, 10, 10)
    down = BookTop(0.59, 0.60, 10, 10)
    candidates = [(12, 123, 0.2, -3)]
    venue = {116: (up, down)}
    assert first(candidates, venue, 0, [[0, 601]], 0, {116: 10799}) is None
    assert first(candidates, venue, 0, [None], 0, {}) is None
    assert first(candidates, venue, 0, [[0, 600]], 0, {}) is None
    assert first(candidates, venue, 0, [[0, 601]], 0, {116: 11600}).limit == 0.60


def test_reject_unresolved_exchange_order():
    from almach_print_path import match

    row = dict(fills=[dict(tx="one", elapsed=9), dict(tx="two", elapsed=10)])
    assert match(row, {"one": {9000}}) is None
    assert match(row, {"one": {9000, 8999}, "two": {8000}}) is None
    matched = match(row, {"one": {9000}, "two": {8000}})
    assert [x["tx"] for x in matched["fills"]] == ["two", "one"]
    assert row["fills"][0]["elapsed"] == 9


def test_high_price_leg_and_window_are_distinct():
    from almach_tail import wallet

    def leg(t, side, p, q):
        return dict(elapsed=t, side=side, price=p, qty=q, cost=q * p, taker=False)

    row = dict(
        s=0,
        winner="Down",
        fills=[
            leg(10, "Up", 0.13, 100),
            leg(275, "Down", 0.994, 500),
            leg(275, "Down", 0.994, 250),
        ],
    )
    res = wallet([row])
    assert res["opposite"] == 750 and res["losses"] == 0
    assert res["net"] == pytest.approx(4.5)
    assert res["entire_net"] == pytest.approx(-8.5)


def test_single_price_fee_reconciliation():
    from almach_terms import historical

    row = [0, "fast", 5, 1, 5, 3.06, 1.94]

    def fee(rate):
        return dict(rate=rate, exponent=1, takerOnly=True)

    assert historical(row, fee(0.05))[5:] == pytest.approx([3.06, 1.94])
    assert historical(row, fee(0.01))[5:] == pytest.approx([3.012, 1.988])


def test_venue_scoring_orders_events_by_timestamp(tmp_path):
    from shadow_audit import venue_at

    book = dict(
        event_type="book",
        asset_id="up",
        timestamp=1000,
        bids=[dict(price=".59", size="8")],
        asks=[dict(price=".60", size="10")],
    )

    def change(stamp, qty):
        return dict(
            event_type="price_change",
            timestamp=stamp,
            price_changes=[
                dict(
                    asset_id="up",
                    side="SELL",
                    price=".60",
                    size=qty,
                    best_bid=".59",
                    best_ask=".60",
                )
            ],
        )

    with gzip.open(tmp_path / "poly.jsonl.gz", "wt") as out:
        for i, event in enumerate((book, change(1250, 6), change(1150, 1), change(1400, 10))):
            out.write(json.dumps([1800 + i, event]) + "\n")
    top, age = venue_at(tmp_path, "up", 1300)
    assert top.ask_size == 6 and age == 50
    assert not venue_at(tmp_path, "up", 900)[0].ask


def test_cover_requires_full_initial_entry_elapsed_time_and_adverse_move():
    from almach_hedge import signals

    # A decline first happens before the embargo, then repeats after 10 seconds.
    warm = [(t, 100.0) for t in range(900)]
    up = BookTop(0.39, 0.40, 10, 10)
    down = BookTop(0.60, 0.61, 10, 10)
    rows = [(i, 100.0 if i < 120 else 99.0 if i < 220 else 98.0, 0, up, down) for i in range(3000)]
    entry = dict(side="Up", elapsed=12.3, price=0.53, initial_qty=5)
    found = dict(signals(entry, rows, warm, 0))
    assert found["move"].tick == 223 and not found["edge"].up
    assert not list(signals(dict(entry, initial_qty=4), rows, warm, 0))
    assert not list(signals(dict(entry, price=0.39), rows, warm, 0))
    assert not list(signals(dict(entry, side="Down"), rows, warm, 0))
