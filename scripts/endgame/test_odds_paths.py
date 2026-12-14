"""Small deterministic markets for causal timing, selection, fills and two-leg risk."""

import json

import numpy as np
import pandas as pd
import pytest

from .odds_pair import first, simulate
from .odds_path import execute, picks
from .odds_validate import select
from .odds_watch import Watch, stream


def tick(ask, shares=10, age=100):
    return [age, ask - 0.01, ask, shares, 1 - ask, 1.01 - ask, 10]


def test_first_move_is_consumed_before_price_filter():
    grid = np.full((1, 900, 9), np.nan)
    for t, ask, lead in [(690, 0.4, -0.15), (720, 0.85, 0.3), (691, 0.4, -0.15), (721, 0.62, 0.3)]:
        grid[0, t] = [*tick(ask), lead, 0.55]
    a = picks(15, grid, selected={("tail", "moving")})
    assert list(a.t) == [720]
    assert select(a, 15, "flip").empty
    w = Watch(15, 0, 100, 4)
    for j in range(30):
        assert w.observe(210 - j, 99.97, *tick(0.4)) is None
    assert w.observe(180, 100.03, *tick(0.85)) is None
    assert w.closed and w.observe(179, 100.03, *tick(0.62)) is None


@pytest.mark.parametrize("iv,base,ask", [(15, 210, 0.61), (60, 1830, 0.41)])
def test_stream_first_event_no_label(iv, base, ask):
    w = Watch(iv, 0, 100, 4)
    for j in range(30):
        assert w.observe(base - j, 99.95, *tick(0.4)) is None
    event = w.observe(base - 30, 100.1, *tick(ask))
    if iv == 15:
        assert event["up"] and event["r"] == 180
    else:
        # Current Up price is below 55 cents.
        assert event is None
    assert w.observe(base - 31, 100.1, *tick(ask)) is None


def test_hourly_catch_and_stale_timestamp():
    w = Watch(60, 0, 100, 4)
    for j in range(30):
        w.observe(1830 - j, 100, *tick(0.8))
    event = w.observe(1800, 100.15, *tick(0.81))
    assert event["rule"] == "mid_catch" and event["prior_ask"] == 0.8
    with pytest.raises(ValueError, match="chronological"):
        w.observe(1798, 100.15, *tick(0.81))
    with pytest.raises(ValueError, match="timestamp"):
        list(stream([json.dumps(dict(iv=60, ws=0, ts=1770, spot_end=1768, proxy=100, sigma=4))]))


def test_arrival_uses_original_direction_limit_and_size():
    g = np.full((3, 900, 9), np.nan)
    for i, ask in enumerate([0.40, 0.65, 0.64]):
        g[i, 722, :7] = tick(ask, shares=2)
    order = pd.DataFrame(dict(i=[0, 1, 2], t=720, up=True, ask=0.64, diff=0.04))
    markets = pd.DataFrame(
        dict(won=[False, True, True], ws=[0, 900, 1800], rate=0.05, cid="id", sigma=5)
    )
    a = execute(15, g, order, markets, 2)
    assert list(a.qty) == [2, 0, 2]
    assert a.pnl.iloc[0] == pytest.approx(-0.824)
    assert a.pnl.iloc[1] == 0 and a.pnl.iloc[2] > 0


def test_one_leg_loss_cannot_be_counted_as_arbitrage():
    quotes = np.zeros((2, 4, 1, 900))
    quotes[:, 0, 0, :] = 0.52
    quotes[:, 2, 0, :] = 5
    quotes[:, 0, 0, 30] = 0.45
    quotes[0, 0, 0, 32] = 0.43
    wins = np.array([[False], [True]])
    i, t, _ = first(quotes)
    assert list(t) == [30]
    a = simulate(quotes, i, t, wins, 2).iloc[0]
    assert a.common == 0 and a.locked == 0 and a.unmatched == a.pnl < 0
    quotes[1, 0, 0, 32] = 0.44
    quotes[1, 2, 0, 32] = 2
    b = simulate(quotes, i, t, wins, 2).iloc[0]
    assert b.common == 2 and b.locked > 0 and b.unmatched < 0
    assert b.locked + b.unmatched + b.bonus == pytest.approx(b.pnl)
