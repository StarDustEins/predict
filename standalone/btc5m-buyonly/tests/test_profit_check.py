from pathlib import Path

import pytest

from btc5m_buyonly.state_machine import BookTop


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "research"))
    import profit_check
    from almach_signal import Intent

    return profit_check, Intent(123, True, 0.60, 0.70, 3.0)


def test_stressed_arrival_uses_only_minimum_available_depth(study):
    sim, sig = study
    venue = {
        i: (BookTop(0.57, 0.58, 10, q), BookTop(0, 0))
        for i, q in zip((128, 129, 130), (8, 1, 6), strict=True)
    }
    stamps = {i: i * 100 for i in venue}
    q, c, missing = sim.fill(venue, stamps, 0, sig, 5, False)
    assert not missing and q == 5 and c == pytest.approx(5 * (0.58 + 0.05 * 0.58 * 0.42))
    assert sim.fill(venue, stamps, 0, sig, 5, True) == pytest.approx((1, 0.612, False))
    venue[129] = (BookTop(0.60, 0.61, 10, 10), BookTop(0, 0))
    assert sim.fill(venue, stamps, 0, sig, 5, True) == (0, 0, False)
    assert sim.fill(venue, stamps, 0, sig, 5, False)[0] == 5
    stamps[129] -= 301
    assert sim.fill(venue, stamps, 0, sig, 5, True) == (0.0, 0.0, True)
    assert sim.fill(venue, stamps, 0, None, 5, True) == (0.0, 0.0, False)


def test_missing_orders_stay_in_daily_results(study):
    sim, _ = study
    rows = [[0, "x", 5, 1, 5, 3, 2], [86400, "x", 5, 1, 0, 0, 0], [172800, "x", 5, 1, 5, 3, -3]]
    result = sim.metrics(rows, {0, 86400, 172800})
    assert result["attempts"] == 3 and result["n"] == 2 and result["wins"] == 1
    assert result["extra"] == pytest.approx(-1.1)
    assert result["extra_no_best_day"] == pytest.approx(-3.05)
    assert len(result["day"]) == 3 and result["no_best_day"] == -3
    with pytest.raises(ValueError):
        sim.metrics(rows + [rows[0]], {0, 86400, 172800})


def test_excluded_hours(study):
    sim, _ = study
    import json

    config = Path(__file__).resolve().parents[1] / "configs/btc_5m_dec6am_v42_clean_ab3.json"
    blocked = json.loads(config.read_text())["blocked_utc_hours"]
    assert not {h for hours in sim.HOURS.values() for h in hours}.intersection(blocked)
    assert len({(d, h) for d, hours in sim.HOURS.items() for h in hours}) == 35
