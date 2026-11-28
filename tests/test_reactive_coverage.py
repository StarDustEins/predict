import json
import unittest
import zlib

from scripts.backtest_reactive_coverage import extra_trade
from scripts.reactive_coverage_entry import depth_purchase, entry_time, purchase


class CoverageEntryTests(unittest.TestCase):
    def setUp(self):
        self.w = dict(
            horizon_min=5,
            end_epoch=400,
            yes_token_id="yes",
            no_token_id="no",
            taker_fee_rate=0.01,
            up_won=1,
        )
        self.t = dict(
            ts=170.0,
            id=1,
            symbol="ETH",
            p_model=0.70,
            yes_bid=0.48,
            yes_ask=0.49,
            no_bid=0.50,
            no_ask=0.51,
        )
        self.book = dict(
            asset_id="yes",
            timestamp="171300",
            min_order_size="5",
            asks=[dict(price="0.50", size="50"), dict(price="0.49", size="10")],
        )
        self.probe = dict(
            status="ok",
            seen_ts=170.05,
            request_ts=171.3,
            received_ts=171.6,
            books=zlib.compress(json.dumps([self.book, {}]).encode()),
        )

    def test_full_depth_fee_and_timing(self):
        expected = 10 + (10 - 10 * (0.49 + 0.01 * 0.49 * 0.51)) / (0.5 + 0.0025)
        self.assertAlmostEqual(depth_purchase(self.book, 0.01), expected)
        self.assertIsNone(depth_purchase({**self.book, "asks": self.book["asks"][1:]}, 0.01))
        self.assertIsNone(depth_purchase({**self.book, "min_order_size": "100"}, 0.01))

        def buy(probe):
            return purchase(self.t, None, probe, True, 0, 0.49, 0.7, self.w)

        self.assertAlmostEqual(buy(self.probe)["shares"], expected)
        for patch in [
            dict(request_ts=170.3),
            dict(seen_ts=176),
            dict(received_ts=170.5),
            dict(status="late_signal"),
        ]:
            self.assertIsNone(buy({**self.probe, **patch}))
        for change in [dict(timestamp="169000"), dict(timestamp="172000"), dict(asset_id="no")]:
            payload = zlib.compress(json.dumps([{**self.book, **change}, {}]).encode())
            self.assertIsNone(buy({**self.probe, "books": payload}))

    def test_zero_windows_prefix_labels_and_inventory(self):
        self.assertFalse(entry_time(5, 241, True))
        self.assertTrue(entry_time(5, 240, True))
        self.assertTrue(entry_time(5, 241, False))
        quotes = [self.t, {**self.t, "ts": 180, "id": 2}]
        self.assertFalse(extra_trade(self.w, quotes[:1], [], None, True))
        a = extra_trade(self.w, quotes, [], None, True)[0]
        b = extra_trade({**self.w, "up_won": 0}, quotes + [{**self.t, "ts": 190}], [], None, True)[
            0
        ]
        for k in ("side", "fill", "signal", "model_ev", "shares"):
            self.assertEqual(a[k], b[k])
        self.assertAlmostEqual(b["net"], -10)
        self.assertEqual(b["stress"], b["net"] - 0.01 * b["shares"])
        self.assertFalse(extra_trade(self.w, quotes, [dict(signal=160, end=400)], None, True))
        cheaper = {**quotes[1], "yes_ask": 0.44, "yes_bid": 0.43}
        self.assertTrue(extra_trade(self.w, [self.t, cheaper], [], None, True))
        self.assertFalse(extra_trade(self.w, [self.t, cheaper], [], None, True, True))
