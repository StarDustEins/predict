import pandas as pd
import pytest
from replay import execute, signals, wait_for_discount
from shadow import Shadow


def tick(s, t, spot=101, age=200, ask=0.85):
    return s.tick(t, spot, 5, 5, age, [ask - 0.01, ask, 10], [1 - ask, 1.01 - ask, 10])


@pytest.mark.parametrize("iv", [15, 60])
def test_first_only(iv):
    s = Shadow(0, iv, 100)
    start = iv * 20
    for t in range(start - 30, start):
        assert not tick(s, t)
    assert not tick(s, start, age=3001)
    assert not tick(s, start + 1, ask=0.91)
    assert tick(s, start + 2, ask=0.90)["cap"] == 0.90
    assert not tick(s, start + 3)


def test_path_and_gap():
    s = Shadow(0, 15, 100)
    for t in range(300, 331):
        assert not tick(s, t, spot=99 if t != 314 else 100)
    for t in range(332, 362):
        assert not tick(s, t, spot=99, ask=0.15)
    assert tick(s, 362, spot=99, ask=0.15)["side"] == "Down"


def test_discount():
    x = pd.DataFrame(
        dict(
            ws=[0] * 5,
            up=[True, False, True, True, True],
            t=[300, 301, 303, 330, 331],
            ask=[0.89, 0.85, 0.88, 0.87, 0.82],
        )
    )
    orders = wait_for_discount(x)
    assert orders.t.tolist() == [330]
    assert orders.cap.iloc[0] == pytest.approx(0.87)


def test_arrival_partial_and_miss():
    x = pd.DataFrame(dict(ws=[0, 900], up=[True, False], cap=[0.9, 0.9]))
    q = pd.DataFrame(dict(a2=[0.87, 0.91], q2=[2, 8]))
    w = pd.DataFrame(dict(ws=x.ws, won=[False, False]))
    g = execute(x, q, w, 15, 2)
    assert g.qty.tolist() == [2, 0]
    assert g.pnl.sum() == pytest.approx(-2 * 0.87 * (1 + 0.05 * 0.13))


def test_model_not_early():
    x = pd.DataFrame(
        dict(
            t=[424, 425],
            ws=0,
            rv=5,
            dv=5,
            distance=40,
            age=0,
            ask=0.89,
            depth=10,
            bid=0.88,
            pair_ask=1.01,
        )
    )
    assert signals(x, 15, pd.Series({0: 5})).t.tolist() == [425]
    assert signals(x.assign(distance=1), 15).empty


@pytest.mark.parametrize("iv,seconds", [(15, 180), (60, 600)])
@pytest.mark.parametrize("side", [1, -1])
def test_smooth_trend_and_gap(iv, seconds, side):
    from math import exp

    s = Shadow(0, iv, 100, recent=True)
    start = iv * 20
    assert not tick(s, start - 2, spot=100.1)
    for j in range(seconds + 1):
        price = 100 * exp(side * (0.002 + 0.005 * j / seconds))
        signal = tick(s, start + j, spot=price, ask=0.85 if side > 0 else 0.15)
        if j < seconds:
            assert not signal
    assert signal["side"] == ("Up" if side > 0 else "Down")
    assert signal["trend_bp"] == pytest.approx(50)
    assert signal["recent_rv"] == pytest.approx(0, abs=1e-9)
    assert signal["pullback_bp"] == pytest.approx(0)
    assert signal["recent_sigma"] == pytest.approx(5 * 0.65**0.5)


@pytest.mark.parametrize(
    "changed",
    [
        {"trend_bp": 1},
        {"trend_bp": -20},
        {"pullback_bp": 6},
        {"recent_rv": 6},
        {"recent_rv": float("nan")},
    ],
)
def test_reject_weak_volatile_or_fading(changed):
    x = pd.DataFrame(
        [
            dict(
                ws=0,
                t=420,
                rv=5,
                dv=5,
                distance=40,
                age=0,
                ask=0.89,
                depth=10,
                bid=0.88,
                pair_ask=1.01,
                trend_bp=15,
                recent_rv=2,
                pullback_bp=1,
            )
        ]
    )
    assert len(signals(x, 15, recent=True)) == 1
    assert signals(x.assign(**changed), 15, recent=True).empty
