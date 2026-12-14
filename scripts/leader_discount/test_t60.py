import numpy as np
import pytest
from replay import DAY
from t60 import FEATURES, ExitPreference, Learner, Window, path
from t60_replay import sell


def rows():
    a = np.zeros((900, 14))
    a[:, 0] = 15
    a[:, 2] = np.arange(900)
    a[:, 3] = 100
    a[:, 4] = 100 + 0.0005 * a[:, 2] + 0.04 * np.sin(a[:, 2] / 7)
    a[:, 6:] = [0.80, 0.81, 5, 5, 0.19, 0.20, 5, 5]
    return a


def test_rolloff_and_terminal():
    a = rows()
    s = a[:, 4]
    p = path(s, 100, 901 - a[:, 2])
    assert p["t60"][300] == pytest.approx(s[241:301].mean())
    held = np.r_[s[251:301], np.repeat(s[300], 10)].mean()
    assert p["roll"][300] == pytest.approx(1e4 * np.log(held / p["t60"][300]))
    assert p["frozen"][871] == pytest.approx((s[842:872].sum() + 30 * s[871]) / 60)
    assert p["frozen"][799] == pytest.approx(s[799])


def test_prefix_invariance():
    a = rows()
    coef = np.random.default_rng(12).normal(0, 0.02, (len(FEATURES), 2))
    w = Window(a, coef)
    for cut in [401, 808, 874]:
        z = Window(a[:cut], coef)
        np.testing.assert_allclose(z.x, w.x[:cut])
        for d in [1, -1]:
            for name, ids in w.exits(d).items():
                np.testing.assert_array_equal(z.exits(d)[name], ids[ids < cut])
        for adaptive in (False, True):
            first = w.entry(adaptive)
            assert z.entry(adaptive) == (first if first is not None and first < cut else None)


def test_delayed_partial_sale_with_rejection():
    a = rows()
    a[803, 6] = 0.60
    a[806, 8] = 2
    a[809, 6] = 0.82
    w = Window(a, np.zeros((len(FEATURES), 2)))
    r = sell(w, 1, np.array([801, 802, 804, 805, 807]), 800, 5, 2)
    assert r["tries"] == 3 and r["sold"] == 5 and r["exit_t"] == 804
    assert r["cash"] == pytest.approx(2 * 0.8 * (1 - 0.05 * 0.2) + 3 * 0.82 * (1 - 0.05 * 0.18))


def test_training_embargo_and_expiry():
    learner = Learner()
    learner.begin(0)
    learner.observe(0, np.ones((2, len(FEATURES))), np.ones((2, 2)))
    assert not learner.begin(DAY).any()
    assert learner.begin(2 * DAY).any()
    assert not learner.begin(16 * DAY).any()


def test_preference_keeps_paper_exits_when_disabled():
    pref = ExitPreference()
    for i in range(10):
        pref.settled(i * 900, 1, 0.1, False)
    assert not pref.enabled(DAY)
    assert pref.enabled(2 * DAY)
    pref.settled(2 * DAY, 5, 1, True)
    assert not pref.enabled(4 * DAY)
    assert not pref.enabled(40 * DAY)
