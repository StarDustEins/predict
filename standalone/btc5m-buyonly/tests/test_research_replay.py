"""Causality, execution costs and sample separation for the offline profit study."""

from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop, OrderIntent, PlaceTakerBuy

NS = 10**9


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import profit_lab

    return profit_lab


def test_market_samples_are_disjoint_and_cover_same_days(lab):
    a, b = (set(lab.sample_hours(batch)) for batch in (0, 1))
    assert len(a) == len(b) == 75
    assert not a & b
    assert {t.date() for t in a} == {t.date() for t in b}


def signal(start=0):
    # At 0.5s there are only 2 shares at the limit, at 1s the quote is too costly.
    prices = [(0.58, 5), (0.60, 2), (0.63, 5), (0.56, 5), (0.56, 5)]
    rows = [
        (
            start * NS + i * NS // 2,
            100.0,
            100.0,
            BookTop(p - 0.01, p, 5, sz),
            BookTop(1 - p, 1.01 - p, sz, 5),
        )
        for i, (p, sz) in enumerate(prices)
    ]
    return start, "Up", rows, PlaceTakerBuy("Up", 5, 0.60, OrderIntent.BUILD)


def test_no_future_fill_or_retry_and_charges_fee(lab):
    assert lab.result(signal(), 1, "hold") is None
    assert lab.result(signal(), 0.5, "ab5") == pytest.approx((2 * (1 - 0.6 - 0.012), 2, 0))
    assert lab.result(signal(), 3, "ab5") is None


def test_terminal_lag_and_match_lag_have_separate_effects(lab):
    signals = [signal(t) for t in (0, 300, 600, 900)]
    assert lab.score(signals, 0.5, "ab5", True)["n"] == 4
    slow = lab.score(signals, 0.5, "ab5", True, terminal_delay=2)
    assert slow["submitted"] == slow["n"] == 2
    assert slow["net"] == pytest.approx(1.552)
    assert slow["stress"] == pytest.approx(1.512)
    missed = lab.score(signals, 1, "ab5", True, terminal_delay=2)
    assert missed["submitted"] == 2 and missed["n"] == 0


def test_paper_score_excludes_pending_and_counts_hedge_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from paper_score import summarize

    buy = dict(
        condition_id="a",
        side="BUY",
        intent="BUILD",
        outcome="Up",
        qty=5,
        price=0.60,
        fee=0.06,
        notional=3.06,
    )
    hedge = dict(buy, intent="HARD_SL", outcome="Down", price=0.8, fee=0.04, notional=4.04)
    r = summarize([buy, hedge, dict(buy, condition_id="b")], {"a": "Down"}, {"a": 0, "b": 300})
    assert r["closed_filled_windows"] == r["pending_filled_windows"] == 1
    assert r["hold"] == -3.06 and r["stop_contribution"] == 0.96
    assert r["net"] == -2.1 and r["stress"] == -2.2


def test_latency_report_separates_fill_and_terminal_populations(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from paper_score import timing

    stats = timing(
        [
            dict(
                timed_out=True,
                terminal_ms=2000,
                first_fill_event_ms=500,
                first_fill_received_ms=800,
            ),
            dict(timed_out=False, terminal_ms=900, first_fill_event_ms=None),
        ]
    )
    assert stats["terminal_n"] == 2 and stats["terminal_p95_ms"] == 2000
    assert stats["first_fill_event_n"] == 1 and stats["first_fill_event_p95_ms"] == 500
    assert stats["first_fill_received_p95_ms"] == 800 and stats["timeouts"] == 1


def test_complementary_book_and_size_do_not_look_ahead(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    from history_books import ticks

    events = [
        (
            "0",
            "1",
            "95",
            "1",
            "false",
            "book",
            "",
            "",
            "",
            "",
            "",
            '[{"price":0.34,"size":7}]',
            '[{"price":0.35,"size":9}]',
        ),
        ("0", "2", "120", "2", "false", "price_change", "BUY", "0.34", "3", "0.34", "0.35", "", ""),
    ]
    frames = dict(ticks(events))
    assert frames[0, 1] == (95, 6500, 6600, 9, 7)
    assert frames[0, 2] == (120, 6500, 6600, 9, 3)
