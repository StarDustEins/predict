"""Synthetic clocks, no network and no production dependencies."""

import numpy as np
import pandas as pd
import pytest
from alpha import factors, late_signal, screen
from alpha_retry import guarded
from alpha_timing import timing
from alpha_walk import rolling


def book(iv):
    cap = 0.94 if iv == 60 else 0.40
    o = pd.DataFrame([dict(cid="x", iv=iv, cap=cap, tau=200)])
    a = cap - 0.01
    q = pd.DataFrame(
        [
            dict(
                cid="x",
                k=k,
                a=a,
                q=10.0,
                bid=a - 0.01,
                age=200,
                pair_ask=1.01,
                valid_both=True,
                spot=50000,
            )
            for k in range(22)
        ]
    )
    return o, q


@pytest.mark.parametrize(
    "qty,price,expected", [(1, 0.90, 1), (5, 0.96, 5), (0, 0.90, 5), (5, np.nan, None)]
)
def test_only_one_revalidation_after_known_miss(qty, price, expected):
    o, q = book(60)
    q.loc[2, ["a", "q"]] = [price, qty]
    g = timing(o, q, 2, o.cap.lt(0), 10, o.cap)
    if expected is None:
        assert g.px.isna().all()
    else:
        assert g.qty.iloc[0] == expected
        assert g.px.iloc[0] == pytest.approx(0.90 if qty == 1 else 0.93)


@pytest.mark.parametrize(
    "cap,age,remaining", [(0.92, 50, 200), (0.94, 6000, 200), (0.94, 50, 99), (np.nan, 50, 200)]
)
def test_followup_needs_signal_fresh_book_time_and_price(cap, age, remaining):
    o, q = book(60)
    q.loc[2, "a"] = 0.95
    q.loc[10, "age"] = age
    o["tau"] = remaining
    g = timing(o, q, 2, o.cap.lt(0), 10, pd.Series([cap]))
    assert g.qty.isna().all()


def test_v3_requires_retry_decision_before_second_arrival():
    o, q = book(15)
    q.loc[2, "a"] = 0.44
    assert guarded(o, q, 2, [3]).qty.iloc[0] == 5
    q.loc[3, "a"] = 0.41
    assert guarded(o, q, 2, [3]).qty.isna().all()
    assert guarded(o, q, 2, [3, 4]).qty.iloc[0] == 5
    q.loc[3, "a"] = 0.39
    q.loc[5, "a"] = 0.41
    assert guarded(o, q, 5, [3, 4]).qty.isna().all()


def test_late_only_if_no_original_signal():
    s = pd.DataFrame(
        [
            dict(
                cid=str(i),
                ws=i,
                iv=15,
                tau=35,
                t=865,
                fixed=24,
                late=True,
                twap=True,
                orig=first,
                ask=0.82,
                bid=0.81,
                pair_ask=1.01,
                age=10,
                depth=10,
                r5=1,
                pf=0.05,
                side=1,
                dv=4,
                rv=4,
                strike=90000,
                projection=90200,
            )
            for i, first in enumerate([np.nan, 180])
        ]
    )
    assert late_signal(s).cid.tolist() == ["0"]


def test_roll_excludes_last_day_and_future_labels():
    rng = np.random.default_rng(123)
    names = (
        "bid_depth depth bid10 depth10 cb cb_move sf pf basis slow ps eth30 eth120 ret120 "
        "ask10 ask ret30 rv ask30 ret10 dv vr cap tau orig btc strike"
    ).split()
    s = pd.DataFrame(rng.uniform(1, 2, (180, len(names))), columns=names)
    s["day"] = np.arange(180) // 2
    s["side"] = 1
    y = pd.Series(rng.normal(size=180))
    old = rolling(s, y)
    altered = rolling(s, y.where(s.day < 59, 1000))
    pd.testing.assert_frame_equal(old[s.day < 70], altered[s.day < 70])
    assert old.loc[120, "asof"] == 58
    assert len(factors(s).columns) == 15
    with pytest.raises(AssertionError):
        screen(s, {})
