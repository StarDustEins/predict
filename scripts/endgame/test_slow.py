from dataclasses import asdict, replace

import numpy as np
import pytest

from .execution import routes
from .shadow import Monitor
from .strategy import COLUMNS, WARMUP, path_quality, signals
from .test_endgame import CTX, quotes


def test_noise_ignores_one_way_trend_but_measures_backtracking():
    ask = np.linspace(0.8, 0.95, 31)
    risk = np.full(31, 2.0)
    z = np.linspace(1, 4, 31)
    age = np.zeros(31)
    noise, floor = path_quality(ask - 0.01, ask, age, z, risk)
    assert np.isnan(noise[:-1]).all()
    assert noise[-1] == pytest.approx(0)
    assert floor[-1] == pytest.approx(0.5)
    ask[15] = ask[10] - 0.04
    noise, _ = path_quality(ask - 0.01, ask, age, z, risk)
    assert noise[-1] == pytest.approx(0.08)
    age[10] = 3001
    assert np.isnan(path_quality(ask - 0.01, ask, age, z, risk)[0][-1])


def test_sparse_polling_and_causality():
    rows = quotes()
    rows[WARMUP, 5] = 4
    for step in (1, 5, 10):
        order = signals(CTX, rows, research=True, cadence=step)["base"]
        assert order["remaining"] == 180 - step
        prefix = rows[: order["index"] + 1]
        assert signals(CTX, prefix, research=True, cadence=step)["base"] == order
        assert "base" not in signals(CTX, prefix[:-1], research=True, cadence=step)
    with pytest.raises(ValueError):
        signals(CTX, rows, cadence=0)


def observe(ctx, rows):
    monitor = Monitor(ctx.iv, ctx.ws, routes=True)
    for row in rows[: WARMUP + 8]:
        item = dict(zip(COLUMNS, row, strict=True))
        item.update(iv=ctx.iv, ws=ctx.ws, ts=ctx.ws + ctx.iv * 60 - int(row[0]))
        if row[0] == ctx.horizon:
            item["context"] = {
                k: v for k, v in asdict(ctx).items() if k not in ("iv", "ws", "horizon")
            }
        yield from monitor.observe(item)


@pytest.mark.parametrize("state", ["retry", "partial", "stale", "lost_lead", "missing"])
def test_recheck_and_shadow_parity(state):
    ctx = replace(CTX, iv=60, horizon=600)
    a = quotes(600)
    a[WARMUP - 10, 4] = 0.94
    a[WARMUP + 2, 4] = 0.93
    if state == "partial":
        a[WARMUP + 2, 4:6] = [0.92, 0.5]
    if state == "stale":
        a[WARMUP + 3, 2] = 5000
    if state == "lost_lead":
        a[WARMUP + 2, 1] = 99
    if state == "missing":
        a[WARMUP + 2, 4] = np.nan
    order = signals(ctx, a, research=True)["base"]
    f = dict(routes(a, ctx, order, True))["checked"]
    assert f["qty"] == {"retry": 5, "partial": 0.5}.get(state, 0)
    events = [e for e in observe(ctx, a) if e["rule"] in ("one_cent", "checked_retry")]
    assert len(events) == (4 if state == "retry" else 2)
    assert events[-1]["cost"] == f["cost"]
    if state == "retry":
        assert events[-1]["ts"] - events[0]["ts"] == 5
        assert events[-2]["ask"] == events[0]["ask"]


def test_save_only_takes_actual_discount():
    rows = quotes()
    rows[WARMUP + 2, 4] = 0.915
    events = [e for e in observe(CTX, rows) if e["rule"] == "save"]
    assert events[0]["ask"] == 0.91 and events[-1]["qty"] == 0
    rows[WARMUP + 2, 4] = 0.91
    events = [e for e in observe(CTX, rows) if e["rule"] == "save"]
    assert events[-1]["qty"] == 5


def test_stale_close_does_not_become_a_fresh_signal():
    monitor = Monitor(15, 0)
    for row in quotes()[: WARMUP + 1]:
        item = dict(zip(COLUMNS, row, strict=True))
        item.update(iv=15, ws=0, ts=900 - int(row[0]))
        item["spot_end"] = item["ts"] - 2
        if row[0] == 180:
            item["context"] = {
                k: v for k, v in asdict(CTX).items() if k not in ("iv", "ws", "horizon")
            }
        assert not monitor.observe(item)


def test_confirmation_rejects_reversal_or_future_quote():
    from .confirm import confirm

    ctx = replace(CTX, iv=60, horizon=600)
    a = quotes(600)
    a[WARMUP - 10, 4] = 0.94
    order = signals(ctx, a)["one_cent"]
    assert confirm(ctx, a[: WARMUP + 3], order, 1)
    assert not confirm(ctx, a, order, 1)
    a[WARMUP + 1, 1] = 99
    assert not confirm(ctx, a[: WARMUP + 3], order, 1)
