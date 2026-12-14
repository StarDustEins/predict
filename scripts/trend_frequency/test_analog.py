"""Causality and execution tests for the historical match study."""

import numpy as np
import pandas as pd
from analog import DAY, Archive, embargo, match_pool, nearest
from analog_checks import null_test
from analog_eval import guards, prices


def test_quote_clock_and_window_uniqueness():
    q = dict(
        start_sec=np.array([DAY, DAY, 2 * DAY, 3 * DAY, 4 * DAY, 5 * DAY, 6 * DAY]),
        t=np.array([301, 300, 360, 361, 300, 300, 300]),
        ask=np.array([0.30, 0.30, 0.34, 0.30, 0.35, 0.30, 0.30]),
    )
    assert embargo(6 * DAY + 2) == 5 * DAY
    assert match_pool(q, 15, 6 * DAY + 2, 300, 0.30).tolist() == [1, 2]
    assert not len(match_pool(q, 15, 6 * DAY + 2, 300, 0.16))


def test_day_concentration_and_small_history():
    s = np.arange(80) // 10 * DAY + np.arange(80) * 900
    score = np.arange(80)
    subset = nearest(score, s, 32, 4)
    assert len(subset) == 32
    assert np.max(np.bincount(s[subset] // DAY)) == 4
    assert nearest(score[:70], s[:70], 32, 4) is None
    assert nearest(score[:63], np.arange(63) * DAY, 32, 4) is None


def test_no_future_ticks_or_flow_in_current_distance():
    a = Archive.__new__(Archive)
    a.p = np.linspace(90000, 90100, 10000)
    a.pre = np.full(190, 90000)
    a.vol = np.full(190, 6.0)
    a.m = pd.DataFrame(dict(sf=np.ones(190) * 0.1, pf=np.ones(190) * 0.03, activity=np.ones(190)))
    start = np.array([5400])
    t = 300
    up = a.features(15, start, t, 1)
    a.p[5700:] = 100.0
    a.vol[95:] = 99
    a.m.loc[95:, "pf"] = -1
    a.pre[91:] = 102.0
    again = a.features(15, start, t, 1)
    for before, after in zip(up, again, strict=True):
        np.testing.assert_array_equal(before, after)
    down = a.features(15, start, t, -1)
    np.testing.assert_allclose(down[0][0, :5], -up[0][0, :5])
    np.testing.assert_allclose(down[1], -up[1])


def test_unavailable_scores_keep_order_and_never_raise_price():
    x = pd.DataFrame(
        dict(
            ask=[0.30, 0.31, 0.18, 0.40],
            cap=[0.35, 0.36, 0.22, 0.45],
            quote_shift=[np.nan, -0.09, -0.1, -0.06],
            quote_match=[np.nan, 0.29, 0.17, 0.6],
            spot_shift=[0] * 4,
            spot_match=[0.3] * 4,
        )
    )
    flags = guards(x, 15)
    assert flags["quote"].tolist() == [False, True, True, False]
    assert not flags["agree"].any()
    out = prices(x, flags["quote"])
    assert out.index.tolist() == [0, 1, 3]
    assert out.cap.tolist() == [0.35, 0.31, 0.45]


def test_control_reuses_identical_number_of_alerts_per_group():
    x = null_test(
        np.array([True, False, True, True]), np.array([1, 1, -5, -5]), np.array([1, 1, 2, 2]), n=100
    )
    assert x["observed"] == x["random_avg"] == -9
    assert x["alerts"] == 3 and x["movable"] == 1
