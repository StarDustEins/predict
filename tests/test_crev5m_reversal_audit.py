from datetime import datetime

import pytest
from scripts.audit_crev5m_reversal import post_entry_path, prior_average, reprice, timers


def test_open_average_uses_preceding_60_closed_seconds():
    prices = {i: i for i in range(101)}
    prices[39] = prices[100] = 1e6
    assert prior_average(prices, 99) == pytest.approx((40 + 99) / 2)


def test_repricing_separates_anchor_and_time_effects():
    at_money = reprice(0, 0, 5, 97, 0.25)
    assert len(at_money) == 3
    for value in at_money.values():
        assert value == pytest.approx(0.5 - 0.25 - 0.05 * 0.25 * 0.75)
    results = reprice(2, -3, 5, 97, 0.25)
    assert results["instant"] > results["anchor_only"] > results["averaged"]
    assert reprice(2, -3, 5, 59, 0.25) == {}


def test_pair_fill_with_its_own_attempt():
    lines = [
        f"2026-12-12T09:23:{second}Z Order{event}(instrument_id=cond, client_order_id={order}, x)"
        for second, event, order in [
            ("06", "Initialized", "A"),
            ("07", "Rejected", "A"),
            ("09.092", "Initialized", "B"),
            ("09.346", "Filled", "B"),
        ]
    ]
    assert timers(lines, "cond") == (
        datetime.fromisoformat("2026-12-12T09:23:09.092Z").timestamp(),
        1,
    )


def test_path_excludes_pre_order_ticks_and_separates_last_minute():
    prices = dict.fromkeys(range(230, 301), 101)
    prices[230] = 80
    prices[240] = 99
    path = post_entry_path(prices, 0, 230, -1, 100)
    assert path["favorable_seconds"] == 1
    assert path["best_gap"] > 0 > path["final_minute_best_gap"]
