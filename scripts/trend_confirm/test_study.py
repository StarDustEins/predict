import pandas as pd
import pytest
from study import execute, select, settle, signals


def candidate(**kwargs):
    fields = dict(
        iv=60,
        ws=3600,
        t=1800,
        stamp=5400,
        distance=60,
        spot_rv_60m_bps=5,
        dvol_1m_bps=5,
        btc_ret_5m_bps=10,
        ret15=15,
        perp5=11,
        spot_ofi_5m=0.1,
        perp_ofi_5m=0.1,
        spot_ofi_15m=0.08,
        perp_ofi_15m=0.08,
        oi15=1,
        age=100,
        ua=0.88,
        da=0.13,
        ub=0.87,
        db=0.12,
        uq=6,
        dq=6,
        ua2=0.89,
        da2=0.12,
        uq2=5,
        dq2=5,
        won=True,
    )
    return dict(fields, **kwargs)


def orders(*rows):
    return select(signals(pd.DataFrame(rows)), "pressure", 1.5, 0.70)


@pytest.mark.parametrize(
    "change",
    [
        dict(age=5001),
        dict(uq=4),
        dict(t=3480),
        dict(t=1740),
        dict(spot_ofi_5m=-0.1),
        dict(perp5=-1),
        dict(distance=30),
        dict(ws=7 * 3600, stamp=7 * 3600 + 1800),
        dict(perp_ofi_15m=0.23),
        dict(perp_ofi_5m=float("nan")),
    ],
)
def test_reject(change):
    assert orders(candidate(**change)).empty


def test_price_and_result_are_not_signal_inputs_from_the_future():
    a = orders(candidate(won=True, ua2=0.91), candidate(t=1860, stamp=5460))
    b = orders(candidate(won=False, ua2=0.88, uq2=2))
    assert a.t.tolist() == b.t.tolist() == [1800]
    assert a.cap.iloc[0] == pytest.approx(0.90)
    assert execute(a).empty
    assert settle(execute(b)).pnl.iloc[0] == pytest.approx(-2 * (0.88 + 0.01 * 0.88 * 0.12))


def test_down_and_oi_optional():
    a = orders(
        candidate(
            iv=240,
            ws=3600,
            t=7200,
            stamp=10800,
            won=False,
            distance=-150,
            btc_ret_5m_bps=-10,
            ret15=-15,
            perp5=-10,
            spot_ofi_5m=-0.1,
            perp_ofi_5m=-0.1,
            da=0.88,
            db=0.87,
            ua=0.13,
            ub=0.12,
            da2=0.89,
            dq2=11,
            oi15=float("nan"),
        )
    )
    g = settle(execute(a))
    assert g.shares.iloc[0] == 5
    assert g.pnl.iloc[0] == pytest.approx(5 * (1 - 0.89 - 0.01 * 0.89 * 0.11))
