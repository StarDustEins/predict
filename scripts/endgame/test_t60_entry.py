"""Causal BTC feature alignment and entry decisions on artificial snapshots."""

import numpy as np
import pandas as pd
import pytest

from .strategy import cost
from .t60_entry import H, features, gates, orient, stats
from .t60_timing import run


@pytest.mark.parametrize("lag", [1, 2, 3])
def test_twap_fixed_seconds_and_lag(lag):
    spot = np.arange(H + 82, dtype=float)[None, :] + 1000
    ref = np.array([1200.0])
    vol = np.array([2.0])
    calc = features(spot, ref, vol, lag)
    for r in (60, 59, 58, 57, 30, 3):
        n = max(0, 60 - r - lag)
        end = spot.shape[1] - r - lag + 2
        known = spot[0, end - n : end]
        expected = (known.sum() + (60 - n) * spot[0, end - 1]) / 60
        assert calc["margin"][0, -r] == pytest.approx(1e4 * np.log(expected / ref[0]))
        assert calc["roll"][0, -r] == pytest.approx(
            1e4 * np.log(spot[0, end - 60 : end].mean() / ref[0])
        )
        changed = spot.copy()
        changed[:, end:] = 1.0
        changed_features = features(changed, ref, vol, lag)
        for key in calc:
            assert changed_features[key][0, -r] == calc[key][0, -r]


def fixture(weak=False):
    m = pd.DataFrame(dict(ws=[10], won=[False], rate=[0.01]))
    book = np.zeros((1, H, 7))
    book[:] = [50, 0.89, 0.90, 100, 0.09, 0.11, 70]
    f = {k: np.ones((1, H)) for k in ("margin", "roll", "drift", "need", "z", "slope")}
    if weak:
        f["margin"] *= -1
    return orient(15, m, f, book)


def trade(p, rule="wait_weak", **kwargs):
    return run(p, gates(p.feat), rule, **kwargs).iloc[0]


def test_weak_rechecks_early_and_on_timeout_without_changing_sides():
    p = fixture(True)
    assert trade(p).r == 58
    p.feat["margin"][0, -59] = 1
    assert trade(p).r == 59
    p.feat["up"][0, -59:] = False
    assert not trade(p).fired
    p.feat["up"][0, -55] = True
    assert trade(p).r == 55


def test_zero_fill_waits_for_ack_and_partial_stops():
    p = fixture()
    p.book[0, -58, 2] = 0.98
    p.book[0, -55, 2:4] = [0.65, 17]
    t = trade(p)
    assert (t.orders, t.first_r, t.r, t.q, t.win) == (2, 60, 57, 17, False)
    assert t.pnl == pytest.approx(-17 * cost(15, 0.65))
    assert t.archive_net == pytest.approx(-17 * (0.65 + 0.01 * 0.65 * 0.35))
    assert trade(p, "repeat").orders == 2
    p.book[0, -58, 2] = np.nan
    assert trade(p).orders == 1 and trade(p).q == 0


def test_expiry_boundary_and_drawdown():
    p = fixture()
    p.feat["valid"][0, :-3] = False
    t = run(p, gates(p.feat), "again")
    assert t.r.iloc[0] == 3 and t.q.iloc[0] == 100
    assert stats(t, 100)["drawdown"] == pytest.approx(-t.pnl.sum())
    assert not trade(p, delay=3).fired
    p.feat["valid"][0, -3] = False
    assert not trade(p).fired


def test_weak_confirmation_is_directional_and_ignores_labels():
    p = fixture()
    p.book[0, -60:] = [30, 0.02, 0.04, 100, 0.96, 0.97, 100]
    raw = {k: -p.feat[k] for k in ("margin", "roll", "drift", "need", "z", "slope")}
    down = orient(15, p.m, raw, p.book)
    t = trade(down)
    assert not t.up and t.win and t.r == 60 and t.price == 0.97
    down.m["won"] = True
    assert trade(down).r == t.r and not trade(down).win
    down.feat["roll"][0] *= -1
    down.feat["drift"][0] *= -1
    assert trade(down).r == 58
