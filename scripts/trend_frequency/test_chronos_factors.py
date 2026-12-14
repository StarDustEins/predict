import numpy as np
import pandas as pd
import pytest
from chronos_factor_eval import update
from chronos_factors import GROUPS, N, panel
from kronos_native import SAMPLES


def test_grid_and_missing():
    b = pd.DataFrame(1.0, index=np.arange(N + 1), columns=GROUPS["all"])
    b["stamp"] = b.index * 60
    b.loc[N, "basis"] = np.nan
    ends = np.array([N * 60, (N + 1) * 60])
    x, valid = panel(b, ends, GROUPS["all"])
    assert x.shape == (2, 12, N)
    assert valid.tolist() == [True, False]
    assert panel(b, ends, GROUPS["risk"])[1].all()
    with pytest.raises(ValueError):
        panel(b.drop(index=50), ends, GROUPS["all"])


def snapshot():
    s = pd.DataFrame(
        [
            dict(
                ws=0,
                iv=15,
                t=635,
                cutoff=600,
                age=200,
                depth=6,
                ask=0.8,
                bid=0.79,
                pair_ask=1.02,
                distance=20,
                **dict(zip(SAMPLES, np.arange(16) - 7.5, strict=True)),
            )
        ]
    )
    return s


def test_dynamic_sign_and_time():
    s = snapshot()
    d = update(pd.concat([s.assign(t=745), s], ignore_index=True), 15)
    assert d[d.signal].t.tolist() == [635]
    assert d.sigma.iloc[1] < d.sigma.iloc[0]
    assert not update(s.assign(distance=-20), 15).up.any()
    assert not update(s.assign(r5=np.nan), 15).signal.any()
    assert not update(s.assign(depth=4), 15).signal.any()
    with pytest.raises(ValueError):
        update(s.assign(t=610), 15)


def test_location_only_changes_drift_rule():
    s = snapshot().assign(distance=5)
    shifted = s.copy()
    shifted[SAMPLES] += 5
    assert update(shifted, 15).score.iloc[0] > update(s, 15).score.iloc[0]
    assert update(shifted, 15, False).score.iloc[0] == update(s, 15, False).score.iloc[0]


def test_pool_with_realized_vol():
    s = snapshot().assign(rv=20, dv=20)
    assert update(s, 15, pool=True).sigma.iloc[0] > update(s, 15).sigma.iloc[0]
    assert not update(s.assign(rv=np.nan), 15, pool=True).signal.any()
