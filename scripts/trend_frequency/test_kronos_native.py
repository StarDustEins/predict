import numpy as np
import pandas as pd
import pytest
from kronos_native import SAMPLES, decide


def book():
    return pd.DataFrame(
        [
            dict(
                ws=0,
                iv=60,
                t=2735,
                cutoff=2700,
                anchor_bps=4,
                distance=30,
                rv=3,
                dv=3,
                bid=0.73,
                ask=0.75,
                pair_ask=1.02,
                age=300,
                depth=5,
                **dict.fromkeys(SAMPLES, 1.0),
            )
        ]
    )


def test_down_and_up():
    s = book()
    row = decide(s, 60).iloc[0]
    assert row.signal and row.up and row.cap == 0.76 and row.votes == 16
    s.distance = -30
    assert not decide(s, 60).signal.any()
    s.anchor_bps = -4
    assert decide(s, 60).signal.all()


def test_cost_depth_missing():
    s = book()
    assert not decide(s.assign(ask=0.92, bid=0.91), 60).signal.any()
    assert not decide(s.assign(depth=4), 60).signal.any()
    assert not decide(s.assign(r1=np.nan), 60).signal.any()
    assert not decide(s.assign(age=5001), 60).signal.any()
    assert not decide(s.assign(distance=0), 60).signal.any()


def test_no_lookahead_or_repeat():
    s = book()
    with pytest.raises(ValueError):
        decide(s.assign(cutoff=2760), 60)
    with pytest.raises(ValueError):
        decide(pd.concat([s, s]), 60)
    with pytest.raises(ValueError):
        decide(s.assign(t=2725), 60, "confirm")
    panel = pd.concat([s.assign(t=2745), s], ignore_index=True)
    d = decide(panel, 60, "confirm")
    assert d.loc[d.signal, "t"].tolist() == [2735]
    assert not decide(panel, 60, "surprise").signal.any()
    panel[SAMPLES[:4]] = -10
    assert not decide(panel, 60, "confirm").signal.any()
    assert decide(panel, 60, "surprise").signal.sum() == 1
