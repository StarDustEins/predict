import numpy as np
import pandas as pd
import pytest
from chronos_calibration import minute_features, train_panel
from chronos_calibration_eval import orders, score
from frequency import START


def candles():
    n = 300
    return pd.DataFrame(
        dict(
            stamp=START - 60 * n + np.arange(n) * 60,
            btc=np.arange(n, dtype=float) + 50000,
            eth=3000.0,
            basis=0.0,
            spot_flow=0.1,
            perp_flow=0.05,
            volume_btc=1.0,
        )
    )


def test_training_cutoff_and_minute_boundary():
    b = candles()
    m = minute_features(b)
    for iv in [15, 60]:
        s = train_panel(iv, m)
        assert (s.ws + 60 * iv < START).all()
        assert s.index.is_monotonic_increasing
    boundary = b.stamp.iloc[150]
    b.loc[b.stamp.ge(boundary), "btc"] *= 2
    pd.testing.assert_frame_equal(m.loc[:boundary], minute_features(b).loc[:boundary])
    with pytest.raises(ValueError):
        minute_features(b.drop(index=50))


def test_overlap_rejected():
    with pytest.raises(ValueError):
        score(pd.DataFrame({"ws": [START]}), 15, {"latest_label": START})


def test_first_signal_veto_does_not_retry():
    x = pd.DataFrame(
        dict(
            t=[635, 645, 655],
            ws=0,
            valid=True,
            v1_prob=0.9,
            cross_prob=0.82,
            consensus_prob=0.82,
            trend=[0.2, -0.6, 1],
            cost_cap=0.84,
        )
    )
    assert orders(x, "veto").empty
    assert orders(x, "rescan").t.tolist() == [645]
    assert orders(x, "consensus").empty
    assert orders(x, "v1").t.tolist() == [635]
    assert orders(x.assign(trend=-0.5), "veto").empty
