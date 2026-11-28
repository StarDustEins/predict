"""The backtest clock is the series the Mac mini process received, in receive order."""

from __future__ import annotations

import sqlite3
import unittest

from scripts.live_series import (
    FeedEvent,
    SeriesRecorder,
    TapeRow,
    anchor_asof,
    ensure_series_schema,
    fill_snapshot,
    inspect_series,
    label_asof,
    load_feed,
    load_tape,
    replay,
    replay_feed_until,
)
from scripts.reactive_paper_service import MarketFeedState


def _row(**overrides) -> TapeRow:
    fields = dict(
        id=1,
        ts=0.0,
        slug="btc-updown-15m-1",
        symbol="BTC",
        horizon_min=15,
        secs_to_end=400.0,
        spot_now=100.0,
        spot_open=100.0,
        open_source="chainlink_twap60",
        p_model=0.70,
        p_entry=0.70,
        taker_p=0.70,
        yes_bid=0.40,
        yes_ask=0.41,
        no_bid=0.58,
        no_ask=0.59,
        yes_bids=((0.40, 30.0),),
        yes_asks=((0.41, 30.0),),
        no_bids=((0.58, 30.0),),
        no_asks=((0.59, 30.0),),
        ret3_bps=0.0,
        d_slope_5s=0.0,
        eth_d_slope_5s=0.0,
        btc_tbi_15s=0.0,
        fee_rate=0.05,
    )
    fields.update(overrides)
    return TapeRow(**fields)


def _kline(recv_ts: float, ident: int, price: float) -> FeedEvent:
    return FeedEvent(
        ident,
        recv_ts,
        "spot_1s",
        "BTCUSDT",
        {
            "sym": "BTCUSDT",
            "is_perp": False,
            "t": int(recv_ts) * 1000,
            "o": price,
            "h": price,
            "l": price,
            "c": price,
            "v": 1.0,
            "V": 0.4,
            "x": False,
        },
    )


class LiveSeriesReplayTest(unittest.TestCase):
    def test_feed_replay_hides_prices_received_later(self) -> None:
        events = [_kline(100.0, 1, 10.0), _kline(200.0, 2, 999.0)]
        early = MarketFeedState()
        replay_feed_until(early, events, 150.0)
        self.assertEqual(early.last_spot["BTCUSDT"], 10.0)

        later = MarketFeedState()
        replay_feed_until(later, events, 200.0)
        self.assertEqual(later.last_spot["BTCUSDT"], 999.0)

    def test_anchor_and_label_use_receive_time(self) -> None:
        events = [
            FeedEvent(1, 100.0, "window_open", "BTC", {"slug": "s", "spot_open": 1.0}),
            FeedEvent(2, 180.0, "window_open", "BTC", {"slug": "s", "spot_open": 2.0}),
            FeedEvent(3, 300.0, "resolve", None, {"slug": "s", "up_won": 1, "spot_end": 2.0}),
        ]
        self.assertEqual(anchor_asof(events, "s", 150.0), 1.0)
        self.assertEqual(anchor_asof(events, "s", 180.0), 2.0)
        self.assertIsNone(label_asof(events, "s", 299.0))
        self.assertEqual(label_asof(events, "s", 300.0), 1)

    def test_decision_replay_does_not_hand_the_strategy_a_future_feature(self) -> None:
        rows = [
            _row(id=1, ts=0.0, p_model=0.70),
            _row(id=2, ts=1.0, p_model=0.10, yes_ask=0.90),
            _row(id=3, ts=1.3, p_model=0.10, yes_ask=0.91),
        ]
        seen = []

        def strategy(view):
            self.assertFalse(hasattr(view, "up_won"))
            seen.append(view.row.p_model)
            if view.row.ts == 0.0:
                self.assertEqual(view.row.p_model, 0.70)
                self.assertNotEqual(view.fill.p_model, view.row.p_model)
            return "UP" if view.row.p_model >= 0.65 else None

        actions = replay(rows, strategy)
        self.assertEqual(seen, [0.70, 0.10, 0.10])
        self.assertEqual(actions[0][1], "UP")
        self.assertEqual(actions[0][2].ts, 1.3)
        self.assertIsNone(fill_snapshot([rows[0], rows[1]], rows[0]))

    def test_ten_second_journal_cannot_fill_the_live_delay(self) -> None:
        coarse = [_row(id=1, ts=0.0), _row(id=2, ts=10.0, p_model=0.10)]
        self.assertIsNone(fill_snapshot(coarse, coarse[0]))
        con = sqlite3.connect(":memory:")
        con.execute(
            """CREATE TABLE market_ticks (
                id INTEGER, ts REAL, slug TEXT, symbol TEXT, horizon_min INTEGER,
                secs_to_end REAL, spot_now REAL, p_model REAL,
                yes_bid REAL, yes_ask REAL, no_bid REAL, no_ask REAL,
                eth_d_slope_5s REAL, btc_tbi_15s REAL
            )"""
        )
        con.executemany(
            "INSERT INTO market_ticks VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (1, 0.0, "s", "BTC", 15, 400, 100, 0.7, 0.4, 0.41, 0.5, 0.6, 0.0, 0.0),
                (2, 10.0, "s", "BTC", 15, 390, 101, 0.1, 0.4, 0.41, 0.5, 0.6, 0.0, 0.0),
            ],
        )
        info, loaded = inspect_series(con, now=10.0)
        self.assertEqual(info.kind, "market_ticks")
        self.assertFalse(info.can_replay_fills)
        self.assertIn("ret3_bps", info.missing)
        self.assertEqual(loaded[0].p_model, 0.7)
        self.assertIsNone(loaded[0].spot_open)

    def test_recorder_roundtrip_keeps_depth_and_ret3(self) -> None:
        con = sqlite3.connect(":memory:")
        ensure_series_schema(con)
        recorder = SeriesRecorder()
        recorder.record_kline("BTCUSDT", False, _kline(100.0, 1, 10.0).payload, 100.0)
        recorder.record_window_open(
            slug="s",
            symbol="BTC",
            horizon_min=15,
            start_epoch=1,
            end_epoch=901,
            spot_open=100.0,
            open_source="chainlink_twap60",
            recv_ts=100.0,
        )
        recorder.record_resolve("s", 1, 101.0, 900.0)
        recorder.record_decision(
            ts=150.0,
            slug="s",
            symbol="BTC",
            horizon_min=15,
            secs_to_end=400.0,
            spot_now=100.0,
            spot_open=100.0,
            open_source="chainlink_twap60",
            spot_eval=100.0,
            secs_eval=40.0,
            p_bs=0.6,
            p_mm=0.55,
            p_model=0.7,
            p_entry=0.68,
            taker_mm=0.55,
            taker_p=0.68,
            yes_bid=0.4,
            yes_ask=0.41,
            no_bid=0.58,
            no_ask=0.59,
            yes_bids=[[0.4, 30.0]],
            yes_asks=[[0.41, 25.0]],
            no_bids=[[0.58, 10.0]],
            no_asks=[[0.59, 12.0]],
            ret3_bps=1.5,
            d_slope_5s=0.2,
            eth_d_slope_5s=0.1,
            btc_tbi_15s=-0.3,
            fee_rate=0.05,
        )
        recorder.record_decision(
            ts=151.0,
            slug="s",
            symbol="BTC",
            horizon_min=15,
            secs_to_end=399.0,
            spot_now=100.2,
            spot_open=100.0,
            open_source="chainlink_twap60",
            spot_eval=100.2,
            secs_eval=39.0,
            p_bs=0.6,
            p_mm=0.55,
            p_model=0.71,
            p_entry=0.69,
            taker_mm=0.55,
            taker_p=0.69,
            yes_bid=0.42,
            yes_ask=0.43,
            no_bid=0.56,
            no_ask=0.57,
            yes_bids=[[0.42, 30.0]],
            yes_asks=[[0.43, 25.0]],
            no_bids=[[0.56, 10.0]],
            no_asks=[[0.57, 12.0]],
            ret3_bps=1.0,
            d_slope_5s=0.2,
            eth_d_slope_5s=0.1,
            btc_tbi_15s=-0.3,
            fee_rate=0.05,
        )
        self.assertEqual(recorder.flush(con), 5)
        tape = load_tape(con)
        self.assertEqual(tape[0].ret3_bps, 1.5)
        self.assertEqual(tape[0].yes_asks, ((0.41, 25.0),))
        self.assertFalse(hasattr(tape[0], "up_won"))
        events = load_feed(con)
        self.assertEqual(anchor_asof(events, "s", 150.0), 100.0)
        self.assertIsNone(label_asof(events, "s", 150.0))
        self.assertEqual(label_asof(events, "s", 900.0), 1)
        info, _ = inspect_series(con, now=151.0)
        self.assertTrue(info.can_replay_fills)


if __name__ == "__main__":
    unittest.main()
