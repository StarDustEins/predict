from dataclasses import asdict, replace

import numpy as np
import pytest

from .replay import match
from .shadow import Monitor
from .strategy import COLUMNS, WARMUP, Context, project, signals

CTX = Context(15, 0, 100, 100, 100, 100, 5, 5)


def quotes(horizon=180):
    n = horizon + WARMUP
    a = np.tile([0, 101, 0, 0.91, 0.92, 5, 0.08, 0.09, 5], (n, 1))
    a[:, 0] = np.arange(n, 0, -1)
    return a


def test_locked_twap_and_volatility():
    a = quotes()
    a[:, 1] = 100 + np.arange(len(a)) ** 2 / 1e6
    p, risk, ok = project(a, 5)
    for j in [121, 241, 242, 270, 290]:
        left = int(a[j, 0]) + 1
        locked = max(0, 60 - left)
        assert ok[j]
        assert p[j] == pytest.approx(
            (a[j - locked : j, 1].sum() + (60 - locked) * a[j - 1, 1]) / 60
        )
        rv = np.diff(np.log(a[j - 101 : j : 5, 1])) * 1e4
        variance = (25 + np.mean(rv**2) * 12) / 2
        duration = left - 40 if left >= 60 else left**3 / 10800
        assert risk[j] ** 2 == pytest.approx(variance * duration / 60 + 4)


def test_first_signal_prefix_and_feed_lag():
    a = quotes()
    first = signals(CTX, a)["no_dip"]
    assert first["remaining"] == 180
    a[WARMUP:, 1] = 90
    assert signals(CTX, a[: WARMUP + 1])["no_dip"] == first
    assert signals(CTX, a)["no_dip"] == first
    assert not signals(CTX, a[:WARMUP])
    assert not signals(replace(CTX, short=np.nan), a)
    with pytest.raises(ValueError):
        signals(CTX, np.delete(a, 50, axis=0))


@pytest.mark.parametrize(
    "column,value", [(1, np.nan), (2, 3001), (2, -1), (4, 0.91), (5, 4.99), (7, 0.2)]
)
def test_invalid_inputs(column, value):
    a = quotes()
    a[:, column] = value
    assert not signals(CTX, a)


def test_hourly_dip_and_staleness():
    c = replace(CTX, iv=60, horizon=600)
    a = quotes(600)
    a[WARMUP - 10, 4] = 0.94
    assert signals(c, a)["fresh_fade"]["remaining"] == 600
    a[WARMUP - 10, 2] = 3001
    assert "fresh_fade" not in signals(c, a)
    a[WARMUP - 10, 2] = 0
    a[WARMUP - 11, 1] = 101.01
    assert "one_cent" not in signals(c, a)


def test_consecutive_and_direction():
    a = quotes()
    a[:, 3:] = [0.02, 0.03, 6, 0.97, 0.98, 5]
    a[:, 1] = 99
    a[WARMUP + 1, 2] = 5000
    out = signals(CTX, a)
    assert out["hold"]["remaining"] == 177
    assert out["endgame"]["remaining"] == 180
    assert not out["hold"]["up"]
    assert not match(a, 15, out["hold"], 2, True)["win"]


def test_no_chase_partial_crash():
    a = quotes()
    order = signals(CTX, a)["no_dip"]
    a[WARMUP + 2, 4:6] = [0.93, 9]
    assert match(a, 15, order, 2, True)["qty"] == 0
    a[WARMUP + 2, 4:6] = [0.45, 1.5]
    fill = match(a, 15, order, 2, False)
    assert fill["qty"] == 1.5
    assert fill["pnl"] == pytest.approx(-1.5 * (0.45 + 0.05 * 0.45 * 0.55))


def test_shadow_one_attempt_and_gap():
    a = quotes()
    for skip in [False, True]:
        monitor = Monitor(15, 0)
        events = []
        for row in a[:130]:
            if skip and row[0] == 178:
                continue
            data = dict(zip(COLUMNS, row, strict=True))
            data.update(ws=0, iv=15, ts=900 - int(row[0]))
            if row[0] == 180:
                data["context"] = {
                    k: v for k, v in asdict(CTX).items() if k not in ("iv", "ws", "horizon")
                }
            events.extend(e for e in monitor.observe(data) if e["rule"] == "no_dip")
        assert [e["event"] for e in events] == ["signal", "unknown" if skip else "simulation"]
        if not skip:
            assert events[1]["qty"] == 5
        with pytest.raises(ValueError):
            monitor.observe(data)


def test_steady_and_discount_require_distinct_quotes():
    a = quotes()
    assert "one_cent" not in signals(CTX, a)
    assert signals(CTX, a)["steady"]["remaining"] == 180
    a[WARMUP - 10, 4] = 0.93
    out = signals(CTX, a)
    assert out["one_cent"]["remaining"] == 180
    assert out["steady"]["remaining"] == 179
    assert "fresh_fade" not in out


def test_skip_without_anchor_or_at_cutoff():
    a = quotes()
    a[:-9, 2] = 4000
    assert not signals(CTX, a)
    a[-10, 2] = 0
    assert signals(CTX, a)["no_dip"]["remaining"] == 10
    assert not signals(replace(CTX, strike=0), a)
