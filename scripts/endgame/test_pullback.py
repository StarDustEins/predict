"""No-lookahead and execution invariants of the offline wait-and-observe rules."""

import numpy as np
import pandas as pd
import pytest

from .pullback import Path, decisions, masks, trend_anchors
from .pullback_eval import paired
from .pullback_watch import Observer
from .strategy import cost


def setup_path(ask, spot, z=None):
    ask = np.array([ask])
    spot = np.array([spot])
    ones = np.ones_like(ask)
    return Path(
        ask, ones if z is None else np.array([z]), spot, spot, ones == 1, ones * 100, ones * 0.8
    )


def test_spot_pullback_needs_recovery_and_discount():
    p = setup_path([0.87, 0.82, 0.85, 0.87, 0.86, 0.79], [0.0, -4.0, -3.0, -2.5, -2.0, -2.0])
    assert list(masks(p)["spot"][0]) == [False, False, False, False, True, True]
    for end in [5, 6]:
        short = setup_path(p.ask[0, :end], p.spot[0, :end])
        _, i, limit = next(decisions(short, {"spot": masks(short)["spot"]}))
        assert i[0] == 4 and limit[0] == 0.86


def test_broken_trend_and_zero_entry():
    p = setup_path([0.8, 0.79, 0.77, 0.76], [0.0, -5.0, -3.0, -2.0], [1.0, 0.0, 1.1, 1.2])
    r = masks(p)
    assert r["dip"].any() and not r["intact"].any() and not r["spot"].any()
    _, i, limit = next(decisions(p, {"spot": r["spot"]}))
    assert i[0] == -1 and np.isnan(limit[0])


def test_confirmed_leader_not_one_second_spike():
    g = np.zeros((1, 900, 9))
    g[:, :, :7] = [100, 0.79, 0.80, 5, 0.2, 0.21, 5]
    g[:, :, 7] = 0.1
    g[:, 440:, 7] = 1.1
    g[:, 455, 7] = -0.1
    a = trend_anchors(15, g)
    assert list(a.t) == [486]


def test_pairing_decomposes_partial_size_and_missed_orders():
    rows = []
    for name, quantities, px in [
        ("now", [5, 5, 2, 0], [0.7, 0.8, 0.9, 0]),
        ("spot", [2, 0, 5, 5], [0.6, 0, 0.8, 0.7]),
    ]:
        for i, (q, price) in enumerate(zip(quantities, px, strict=True)):
            win = float(i % 2 == 0)
            net = q * (win - cost(60, price))
            rows.append(
                dict(iv=60, ws=i, win=win, rule=name, qty=q, price=price, pnl=net, limit_net=net)
            )
    frame = paired(pd.DataFrame(rows))
    x = frame[frame.rule == "spot"]
    assert x.saved.sum() > 0 and x.missed.sum() > 0 and x.avoided.sum() > 0
    assert x.extra.sum() < 0
    assert x.delta.sum() == pytest.approx((x.saved - x.missed + x.avoided + x.extra).sum())


def test_pairing_uses_historical_quote_and_checks_current_before_observing():
    plain = Observer(60, 0, 100, 4, lag=3)
    guarded = Observer(60, 0, 100, 4, lag=3, recheck=True)

    def run(w):
        events = []
        for t in range(1770, 1808):
            ref = t - 2
            spot = (
                100
                if ref < 1800
                else (100.30 if ref == 1800 else 100.25 if ref == 1801 else 100.27)
            )
            ask = 0.80 if t < 1801 else (0.78 if t < 1804 else 0.82)
            event = w.observe(t, t - 3, spot, 20, ask - 0.01, ask, 5, 1 - ask, 1.01 - ask, 5)
            if event:
                events.append(event)
        return events

    assert run(guarded) == []
    e = run(plain)
    assert len(e) == 1 and e[0]["book_ts"] == 1802 and e[0]["received_ts"] == 1804
    assert e[0]["limit"] == 0.78


def test_gap_rejected():
    w = Observer(15, 0, 100, 5)
    with pytest.raises(ValueError, match="Gap"):
        w.observe(692, 691, 100, 20, 0.7, 0.71, 5, 0.29, 0.30, 5)
