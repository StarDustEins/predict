"""Tests for offline trend diagnostics. Synthetic data needs no local market dump."""

import numpy as np
import pandas as pd
import pytest
from frequency import DAY, SPLIT, START
from history import classify, fit
from history_levels import classify as level
from history_reprice import calibrate, execution, paired_ci


def test_direction_and_missing_are_distinct():
    a = pd.Series([2, -1, 0, np.nan])
    b = pd.Series([-3, 1, 1, 3])
    assert classify(a, b).tolist() == ["+-", "-+", "0+", ""]


@pytest.mark.parametrize("direction", [1, -1])
def test_break_and_return_symmetry(direction):
    prior = np.arange(90, 111)
    low, high = (prior * direction).min(), (prior * direction).max()
    assert level(15, prior * direction, np.full(31, low - 1)) == "outside"
    assert level(15, prior * direction, np.r_[low - 1, np.full(30, low)]) == "reclaimed"
    assert level(15, prior * direction, np.r_[low - 1, np.full(29, low)]) == "crossing"
    assert level(15, prior * direction, np.full(31, low)) == "no_break"
    assert level(60, prior * direction, np.full(31, high + 1)) == "sustained"
    assert level(60, prior * direction, np.r_[high + 1, np.full(30, high)]) == "failed"


def test_training_cutoff_and_non_feature_columns():
    with pytest.raises(AssertionError):
        fit(pd.DataFrame({"day": [SPLIT]}))
    rng = np.random.default_rng(103)
    names = ["pulse", "early_move", "old_z", "last_z", "delta", "relative_vol"]
    q = pd.DataFrame(rng.normal(size=(30, len(names))), columns=names)
    q = q.assign(ws=START, t=305, ask=0.28, label=rng.integers(0, 2, len(q)), weight=1.0)
    test = q.assign(ws=START + DAY * SPLIT)
    probs = calibrate(q, test, True)
    changed = test.assign(label=1 - test.label, won=True, win=False, a2=0.99)
    np.testing.assert_array_equal(probs, calibrate(q, changed, True))
    with pytest.raises(AssertionError):
        calibrate(test, q, True)


def test_reprice_never_increases_price_or_retries_partial():
    x = pd.DataFrame(dict(ws=[1, 2], won=True, twap=True, qty=0, px=0, win=False, cost=0, pnl=0))
    s = x[["ws"]].assign(up=True, cap=0.40, a2=0.31, q2=[1, 5], a5=0.28, q5=5)
    result = execution(s, x, 15, pd.Series([0.32, 0.30]))
    assert result.qty.tolist() == [1, 5]
    assert result.px.tolist() == [0.31, 0.28]
    with pytest.raises(AssertionError):
        execution(s, x, 15, s.cap + 0.01)


def test_paired_blocks_include_all_days():
    assert paired_ci([0, 0], [60, 89]).tolist() == [0, 0]
    assert paired_ci(np.ones(30), np.arange(60, 90)).tolist() == [30, 30]
