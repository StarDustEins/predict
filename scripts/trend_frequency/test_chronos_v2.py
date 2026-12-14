import numpy as np
import pandas as pd
import pytest
from chronos_v2 import context
from chronos_v2_eval import decisions


def test_closed_only():
    b = pd.DataFrame(dict(stamp=np.arange(10) * 60, btc=np.arange(10, dtype=float)))
    b.loc[6, "btc"] = np.nan
    x, ok = context(b, np.array([360, 420]), ["btc"], 4)
    assert x[0, 0].tolist() == [2, 3, 4, 5]
    assert ok.tolist() == [True, False]
    with pytest.raises(ValueError):
        context(b, np.array([350]), ["btc"], 4)


def book():
    return pd.DataFrame(
        dict(
            ws=0,
            t=[605, 635, 715, 725, 735],
            distance=20,
            depth=6,
            bid=0.8,
            ask=0.81,
            pair_ask=1.02,
            age=1,
            startsd=5,
            refreshsd=4,
            v1sd=5,
            startmu=0,
            refreshmu=0,
            v1mu=0,
        )
    )


def test_refresh_not_visible_early():
    s = book().assign(startsd=200)
    wait = dict(start=3, refresh=6, v1=3)
    assert decisions(s, 15, "rolling", wait).t.tolist() == [735]
    assert decisions(s, 15, "static", wait).empty
    assert decisions(s.assign(refreshsd=200), 15, "rolling", wait).empty
    assert decisions(s, 15, "handoff", wait).t.tolist() == [635]


def test_latency_and_first_order():
    s = book()
    wait = dict(start=4, refresh=3, v1=3)
    assert decisions(s, 15, "fast", wait).t.tolist() == [605]
    assert decisions(s, 15, "rolling", wait).t.tolist() == [635]
    wait["start"] = 6
    assert decisions(s, 15, "fast", wait).t.tolist() == [635]
    assert decisions(s.assign(depth=4), 15, "fast", wait).empty


def test_online_scale_cannot_see_current_or_future():
    from chronos_v2_eval import lagged_scale

    x = pd.Series(np.ones(100))
    x.iloc[40:] = 10
    assert lagged_scale(x).iloc[40] == 1
    assert lagged_scale(x).iloc[41] > 1
    assert lagged_scale(x).iloc[-1] == 2
