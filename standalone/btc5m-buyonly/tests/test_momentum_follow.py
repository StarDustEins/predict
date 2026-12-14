from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture(autouse=True)
def research_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))


def test_notional_limits_and_partial_depth():
    from momentum_follow import one_dollar

    qty, cost, net = one_dollar(5, 0.60, True)
    assert qty == pytest.approx(1 / 0.60)
    assert cost == pytest.approx(1.02)
    assert net == pytest.approx(qty - cost)
    assert one_dollar(0.5, 0.60, False) == pytest.approx((0.5, 0.306, -0.306))
    assert one_dollar(0, 0.60, False) == (0, 0, 0)
    for limit in (0.53, 0.82):
        assert 1 < one_dollar(5, limit, False)[1] <= 1.05
    with pytest.raises(ValueError):
        one_dollar(-1, 0.53, False)


def test_skip_fifth_only_in_complete_six_window_blocks():
    from momentum_follow import quiet_blocks

    rows = [[s * 300, "", 0, int(s == 4), int(s == 4)] for s in range(6)]
    assert quiet_blocks(rows) == dict(total=1, no_intent=1, no_fill=1)
    rows[-1][3] = 1
    assert quiet_blocks(rows) == dict(total=1, no_intent=0, no_fill=1)
    del rows[4]
    assert quiet_blocks(rows)["total"] == 0


def test_no_inference_from_a_missing_book():
    from shadow_audit import explain

    up = BookTop(0.59, 0.60, 2, 2)
    for age, reason in (
        (None, "book_absent"),
        (-1, "future_timestamp"),
        (1501, "book_stale"),
        (250, "book_invalid"),
    ):
        sig, row = explain(123, 0.69, 3, up, BookTop(0, 0), (55, age))
        assert sig is None and row["reason"] == reason and row["possible"]


@pytest.mark.parametrize(
    "move,prob,bid,ask,qty,reason",
    [
        (-1.9, 0.20, 0.59, 0.60, 2, "move"),
        (-2, 0.20, 0.48, 0.49, 2, "price"),
        (-2, 0.20, 0.59, 0.60, 0, "depth"),
        (-2, 0.20, 0.55, 0.60, 2, "spread"),
        (-2, 0.38, 0.59, 0.60, 2, "edge"),
        (-2, 0.20, 0.59, 0.60, 2, "qualified"),
    ],
)
def test_explain_preserves_frozen_rule(move, prob, bid, ask, qty, reason):
    from almach_signal import decide
    from shadow_audit import explain

    up, dn = BookTop(0.39, 0.40, 10, 10), BookTop(bid, ask, 10, qty)
    intent, record = explain(123, prob, move, up, dn, (100, 70))
    assert intent == decide(123, prob, move, up, dn)
    assert record["reason"] == reason
    assert record["fair"] == pytest.approx(1 - prob)


def test_original_bid_filter_cannot_use_a_future_signal():
    from almach_signal import Intent
    from momentum_stop import NS, StopNew

    start = 1_797_061_500
    when = start * NS + 123 * (NS // 10)
    stop = StopNew(start, Intent(123, True, 0.64, 0.70, 2.1))
    assert not stop.blocked(when - 1)
    assert stop.blocked(when)
    assert not stop.observe(when + NS, 500)
    assert not StopNew(start, None).blocked(when + 200 * NS)


def test_endpoint_is_diagnostic_only_and_expires():
    from shadow_audit import boundary_quote, timeline

    endpoint = boundary_quote({"bids": [{"price": "0.99"}], "asks": []}, "book")
    assert endpoint == (0.99, 1)
    assert boundary_quote({"best_bid": "0", "best_ask": "0.01"}, "price_change") == (0, 0.01)
    empty = BookTop(0, 0)
    rows = [(1050, 1000, empty, endpoint), (2800, 2800, empty)]
    at = timeline(rows, 0, diagnostics=True)
    assert at(1049) == (empty, None, None)
    assert at(1050) == (empty, 50, endpoint)
    assert at(2501) == (empty, 1501, None)
    assert at(2800) == (empty, 0, None)
    assert timeline(rows, 0)(1050) == (empty, 50)
