import numpy as np
import pandas as pd
import pytest
from evaluate import policy
from frequency import features, fill
from retry import limit, retry
from walk import choice


def row(**kwargs):
    return dict(
        dict(
            iv=60,
            ws=0,
            up=True,
            t=1205,
            age=100,
            ask=0.89,
            bid=0.88,
            depth=9,
            pair_ask=1.01,
            distance=60,
            rv=5,
            dv=5,
            r5=2,
            p5=3,
            r15=4,
            prev=0.85,
            perp_flow=0.1,
            spot_flow=0.1,
            a2=0.90,
            q2=10,
            a5=0.80,
            q5=10,
            cap=0.91,
        ),
        **kwargs,
    )


def windows(won=True):
    return pd.DataFrame([dict(ws=0, won=won, twap=True)])


@pytest.mark.parametrize(
    "changes",
    [
        dict(t=1195),
        dict(t=3515),
        dict(age=5001),
        dict(depth=4),
        dict(ask=0.95),
        dict(r5=-46),
        dict(perp_flow=0.25),
        dict(distance=10),
        dict(pair_ask=1.05),
    ],
)
def test_rejects(changes):
    s = features(pd.DataFrame([row(**changes)]))
    assert policy(s, windows(), 60, True)[0].empty


def test_first_only_independent_of_future_labels():
    s = features(pd.DataFrame([row(a2=0.95), row(t=1215)]))
    o, _ = policy(s, windows(), 60, True)
    assert o.t.tolist() == [1205]
    assert fill(o, windows(), 60).empty
    assert policy(s, windows(False), 60, True)[0].equals(o)


@pytest.mark.parametrize(
    "price,size,expected",
    [(0.92, 5, 2), (0.90, 1, 1), (0.90, 0, 2), (0.90, 5, 1), (np.nan, np.nan, None)],
)
def test_retry_never_supplements_a_partial_or_unconfirmed_fill(price, size, expected):
    s = pd.DataFrame([row(iv=15, a2=price, q2=size)])
    g = retry(s, windows(), 2, True)
    if expected is None:
        assert g.empty
        return
    assert g.attempt.tolist() == [expected]
    qty = size if expected == 1 else 5
    assert g.qty.iloc[0] == qty
    px = g.px.iloc[0]
    assert g.pnl.iloc[0] == pytest.approx(qty * (1 - px - 0.05 * px * (1 - px)))


def test_budget_needs_fair():
    s = pd.DataFrame([dict(cap=0.34, a0=0.30, fair=f) for f in (0.38, 0.41, np.nan)])
    np.testing.assert_allclose(limit(s, True), [0.34, 0.36, 0.34])


def test_selection_cannot_use_yesterday_or_today():
    pnl = pd.DataFrame(dict(early=[1] * 18, rev=[0] * 18))
    pnl.loc[16:, "rev"] = 100
    assert choice(pnl).iloc[-1] == "early"
