import numpy as np
import pandas as pd
from chronos_pre90 import sustained
from chronos_pre90_prior import before


def test_strict_barrier_without_future_selection():
    w = pd.DataFrame(dict(ws=[1, 2, 3, 4, 5], first90=[np.nan, 105, 104, 106, 300]))
    o = pd.DataFrame(
        dict(ws=w.ws, t=105, ask=[0.85, 0.83, 0.8, 0.89, 0.90], cap=[0.86, 0.84, 0.81, 0.90, 0.91])
    )
    x = before(o, w)
    # A barrier crossed after order submission cannot be used to drop that order.
    assert x.ws.tolist() == [1, 4]
    assert x.cap.tolist() == [0.86, 0.89]


def test_confirmation_rejects_gaps_flips_and_window_boundaries():
    s = pd.DataFrame(
        dict(ws=[1] * 6 + [2] * 3, t=[1, 2, 3, 5, 6, 7, 8, 9, 10], up=[True] * 5 + [False] * 4)
    )
    mask = pd.Series(True, index=s.index)
    assert s[sustained(s, mask)].t.tolist() == [3, 10]
    mask.iloc[1] = False
    assert s[sustained(s, mask)].t.tolist() == [10]
