import math
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from scripts.backtest_closed_entry import replay_window
from scripts.reactive_paper_service import ReactivePaperService, taker_entry_signal


class ClosedTakerEntryTests(unittest.TestCase):
    def test_closed_features_ignore_the_live_bar(self):
        rng = np.random.default_rng(123)
        frames = []
        for _ in range(2):
            closes = 100 + rng.uniform(-1, 1, 500)
            frames.append(
                pd.DataFrame(
                    dict(
                        open=closes,
                        close=closes,
                        high=closes + 1,
                        low=closes - 1,
                        volume=rng.uniform(10, 20, 500),
                        p_volume=10.0,
                        p_taker_buy_base=7.0,
                    )
                )
            )
        closed = ReactivePaperService._compute_pair_features(*(f.iloc[:-1] for f in frames))
        for frame in frames:
            frame.iloc[-1] *= 50
        live = ReactivePaperService._compute_pair_features(*frames)
        for reference, actual in zip(closed, live, strict=True):
            np.testing.assert_allclose(actual[-2], reference[-1], rtol=0, atol=1e-13)

    def test_delivery_clock_and_window_label_do_not_change_entry(self):
        def tick(ts, offer=0.4):
            return SimpleNamespace(
                ts=ts,
                secs_to_end=1000 - ts,
                symbol="ETH",
                taker_fee_rate=0.01,
                yes_ask=offer,
                no_ask=0.61,
                yes_bid=0.39,
                no_bid=0.59,
                closed=0.56,
                p_model=0.56,
                ret3=0.0,
                slope=0.0,
            )

        prefix = [tick(200), tick(210)]
        self.assertEqual(replay_window(prefix, "closed", 1), [])
        # 下一张盘口才可模拟成交，若已经跳价或跨越行情缺口则放弃。
        self.assertEqual(replay_window(prefix + [tick(220, 0.42)], "closed", 1), [])
        self.assertEqual(replay_window(prefix + [tick(240)], "closed", 1), [])
        path = prefix + [tick(220), tick(230)]
        win = replay_window(path, "closed", 1)[0]
        lose = replay_window(path, "closed", 0)[0]
        self.assertEqual((win["side"], win["fill_ts"]), (lose["side"], lose["fill_ts"]))
        self.assertEqual(win["fill_ts"], 220)
        self.assertAlmostEqual(win["shares"], 10 / (0.4 + 0.01 * 0.4 * 0.6))
        self.assertEqual(lose["net"], -10)
        self.assertIsNone(taker_entry_signal(math.nan, 0.4, 0.61, 0.01, 0.012, 0))
        self.assertIsNone(taker_entry_signal(0.56, 0.4, 0.61, 0.01, 0.012, -9))
