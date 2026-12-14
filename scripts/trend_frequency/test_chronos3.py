import numpy as np
import pandas as pd
import pytest
from chronos3_local import LEVELS, contexts


def test_chronos_joint_cutoff():
    b = pd.DataFrame(
        dict(stamp=np.arange(10) * 60, btc=np.arange(10) + 1, eth=20, volume_btc=3, flow_btc=-2)
    )
    x = contexts(b, np.array([300, 480]), 4)
    assert x.shape == (2, 4, 4)
    assert x[0, :, -1].tolist() == [5, 20, 3, -2]
    b.loc[5:, "btc"] = 999
    np.testing.assert_array_equal(contexts(b, np.array([300]), 4)[0], x[0])
    with pytest.raises(ValueError):
        contexts(b.drop(index=2), np.array([300]), 4)
    with pytest.raises(ValueError):
        contexts(b, np.array([310]), 4)
    with pytest.raises(ValueError):
        contexts(b, np.array([120]), 4)


def test_chronos_quantile_grid():
    assert len(LEVELS) == 16
    np.testing.assert_allclose(np.diff(LEVELS), 1 / 16)
    np.testing.assert_allclose(np.array(LEVELS) + LEVELS[::-1], 1)


def test_paired_includes_unchanged_windows(tmp_path, monkeypatch):
    import chronos3_eval as evaluation

    monkeypatch.setattr(evaluation, "OUT", tmp_path)
    for name in ["btc", "joint"]:
        (tmp_path / name).mkdir()
    pd.DataFrame(dict(ws=[0, 86400, 172800, 259200])).to_csv(
        tmp_path / "btc/returns60.csv", index=False
    )
    pd.DataFrame(dict(ws=[0, 86400], pnl=[1, -4])).to_csv(
        tmp_path / "btc/surprise60_fills.csv", index=False
    )
    pd.DataFrame(dict(ws=[0, 172800], pnl=[1, -2])).to_csv(
        tmp_path / "joint/surprise60_fills.csv", index=False
    )
    result = evaluation.paired(60, "surprise")
    assert result["common"] == result["joint_only"] == result["btc_only"] == 1
    assert result["delta"] == 2 and result["ex_best_day"] == -2
