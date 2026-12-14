import numpy as np
import pandas as pd
from chronos_early_eval import combine, decompose, paired_delta


def test_displaced_signals_and_failed_ioc():
    # Same direction, reversal, new trade, missed fill, then late-only fallback.
    early = pd.DataFrame(
        dict(ws=[1, 2, 3], up=[True, False, True], px=[0.7, 0.75, 0.8], pnl=[0.3, -0.75, 0.2])
    )
    late = pd.DataFrame(
        dict(ws=[1, 2, 4, 5], up=True, px=[0.8, 0.85, 0.8, 0.9], pnl=[0.2, 0.15, 0.2, 0.1])
    )
    attempts = pd.DataFrame(dict(ws=[1, 2, 3, 4, 6]))
    result = combine(early, late, attempts)
    assert result.ws.tolist() == [1, 2, 3, 5]
    p = pd.DataFrame(decompose(early, late, attempts)).set_index("group")
    assert p.n.eq(1).all()
    np.testing.assert_allclose(p.loc["same", "saved_cents"], 10)
    np.testing.assert_allclose(p.delta, [0.1, -0.9, 0.2, -0.2])
    delta = paired_delta(result, late, pd.Series([1, 2, 3, 4, 5, 6]))
    np.testing.assert_allclose(p.delta.sum(), delta["delta"])


def test_no_early_order_preserves_late_trades():
    late = pd.DataFrame(dict(ws=[1], pnl=[1.0]))
    pd.testing.assert_frame_equal(combine(late.iloc[:0], late, late.iloc[:0]), late)
