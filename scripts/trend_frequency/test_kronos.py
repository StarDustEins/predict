"""No GPU or network required."""

import numpy as np
import pandas as pd
import pytest
from kronos_eval import adverse, forecasts
from kronos_infer import N, candles, prepare


def test_closing_boundary():
    x = np.arange((N * 3 + 10) * 5, dtype=float).reshape(-1, 5)
    got = candles(x, 0, N * 180, 3)
    assert got.shape == (N, 6)
    assert got[0, :5].tolist() == [0, 11, 2, 13, 27]
    x[3 * N :] = 1e7
    np.testing.assert_array_equal(got, candles(x, 0, N * 180, 3))


def test_candle_grid(tmp_path):
    n = 8000
    b = pd.DataFrame(dict(stamp=np.arange(n) * 60, open=100, high=101, low=99, close=100, volume=1))
    b.to_csv(tmp_path / "bars.csv.gz", index=False)
    events = pd.DataFrame(dict(ws=[360000, 360000], iv=[15, 60], t=[135, 3505]))
    events.to_csv(tmp_path / "events.csv", index=False)
    records = prepare(tmp_path)
    for (ws, iv, t, mode, end, step), _ in records:
        assert ws + iv * 60 == end + step * 60
        assert ws + t - end >= 30
        if mode == "rolling":
            assert ws + t - end < 90
    b.drop(index=4).to_csv(tmp_path / "bars.csv.gz", index=False)
    with pytest.raises(AssertionError):
        prepare(tmp_path)


def test_no_label_or_duplicate_forecasts(tmp_path):
    x = pd.DataFrame(
        dict(
            ws=[0, 0], iv=15, t=300, mode=["open", "rolling"], end=[0, 240], step=[15, 11], last=100
        )
    )
    for j in range(8):
        x[f"c{j}"] = 101 if j < 2 else 97
    path = tmp_path / "pred.csv"
    x.to_csv(path, index=False)
    assert forecasts(path).vote.eq(0.25).all()
    pd.concat([x, x]).to_csv(path, index=False)
    with pytest.raises(AssertionError):
        forecasts(path)


def test_direction_threshold():
    x = pd.DataFrame(dict(up=[True, False, True, False], rolling_vote=[0.25, 0.75, 0.375, 0.625]))
    assert adverse(x, "rolling").tolist() == [True, True, False, False]


def test_block_draws_use_resampled_denominator():
    from kronos_eval import mean_interval

    assert mean_interval(np.ones(7), np.array([61, 62, 65, 65, 65, 66, 68])).tolist() == [1, 1]


def test_pool_preserves_identical_decision_clocks():
    from kronos_eval import pool

    p = pd.DataFrame(dict(ws=[0], iv=15, t=135, mode="open", end=0, step=15, last=100, vote=0))
    for i in range(8):
        p[f"c{i}"] = 98
    q = p.copy()
    q["vote"] = 1
    for i in range(8):
        q[f"c{i}"] = 104
    result = pool(p, q)
    assert result.pred.iloc[0] == 101 and result.vote.iloc[0] == 0.5
    with pytest.raises(AssertionError):
        pool(p, q.assign(t=140))
