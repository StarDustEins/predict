from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from predict.cli import app
from predict.strategies.price_action import (
    PriceActionConfig,
    PriceActionNext5Strategy,
    add_candlestick_features,
    backtest_price_action,
    build_price_action_frame,
    signal_from_row,
)


def _minute_bars(count: int) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=count, freq="min", tz="UTC")
    close = np.arange(101.0, 101.0 + count)
    return pd.DataFrame(
        {
            "open_time": index,
            "open": close,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        }
    )


def _row(open_: float, high: float, low: float, close: float) -> pd.Series:
    frame = pd.DataFrame(
        [{"open": open_, "high": high, "low": low, "close": close, "valid": True}]
    )
    row = add_candlestick_features(frame).iloc[0]
    row["decision_time"] = pd.Timestamp("2026-01-01 00:05", tz="UTC")
    row["bullish_pin"] = False
    row["bearish_pin"] = False
    for timeframe in ("5m", "15m", "30m", "1h"):
        for period in (30, 99, 220):
            row[f"ma{period}_{timeframe}"] = np.nan
    return row


class PriceActionTests(unittest.TestCase):
    def test_candlestick_ratios_and_pin_rules(self) -> None:
        hammer = _row(100.0, 100.5, 97.0, 100.2)
        self.assertAlmostEqual(hammer["body_ratio"], 0.2 / 3.5)
        self.assertAlmostEqual(hammer["lower_wick_ratio"], 3.0 / 3.5)
        self.assertAlmostEqual(hammer["upper_wick_ratio"], 0.3 / 3.5)
        self.assertAlmostEqual(hammer["close_location"], 3.2 / 3.5)

        star = _row(100.0, 103.0, 99.5, 99.8)
        self.assertAlmostEqual(star["upper_wick_ratio"], 3.0 / 3.5)
        self.assertAlmostEqual(star["lower_wick_ratio"], 0.3 / 3.5)
        self.assertAlmostEqual(star["close_location"], 0.3 / 3.5)

    def test_hammer_at_support_predicts_next_up(self) -> None:
        row = _row(100.0, 100.5, 97.0, 100.2)
        row["bullish_pin"] = True
        row["ma30_5m"] = 99.5
        signal = signal_from_row(row)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "UP")
        self.assertEqual(signal.pattern, "hammer")
        self.assertEqual(signal.target_start, row["decision_time"])
        self.assertEqual(signal.score, 1)
        self.assertEqual(signal.confluences[0].kind, "support_retest")

    def test_shooting_star_at_resistance_predicts_next_down(self) -> None:
        row = _row(100.0, 103.0, 99.5, 99.8)
        row["bearish_pin"] = True
        row["ma99_1h"] = 100.5
        signal = signal_from_row(row)
        self.assertIsNotNone(signal)
        assert signal is not None
        self.assertEqual(signal.direction, "DOWN")
        self.assertEqual(signal.confluences[0].timeframe, "1h")
        self.assertEqual(signal.confluences[0].kind, "resistance_rejection")

    def test_pin_without_ma_confluence_waits(self) -> None:
        row = _row(100.0, 100.5, 97.0, 100.2)
        row["bullish_pin"] = True
        row["ma30_5m"] = 90.0
        self.assertIsNone(signal_from_row(row))

    def test_native_ma_and_higher_timeframe_are_closed(self) -> None:
        config = PriceActionConfig(ma_periods=(2,))
        frame = build_price_action_frame(_minute_bars(40), config)
        at_0015 = pd.Timestamp("2026-01-01 00:15", tz="UTC")
        at_0020 = pd.Timestamp("2026-01-01 00:20", tz="UTC")
        self.assertEqual(frame.loc[at_0015, "ma2_5m"], 117.5)
        self.assertEqual(
            frame.loc[at_0015, "available_15m"],
            pd.Timestamp("2026-01-01 00:15", tz="UTC"),
        )
        # 00:20 的 5m 在 00:25 收盘，只能看到 00:15 已收盘的 15m，
        # 不能使用正在形成的 00:15~00:30。
        self.assertEqual(
            frame.loc[at_0020, "available_15m"],
            pd.Timestamp("2026-01-01 00:15", tz="UTC"),
        )
        self.assertTrue(pd.isna(frame.loc[at_0020, "ma2_15m"]))

    def test_backtest_settles_on_immediately_next_bar(self) -> None:
        row = _row(100.0, 103.0, 99.5, 99.8)
        row["bearish_pin"] = True
        row["ma30_5m"] = 100.5
        row["next_valid"] = True
        row["next_open"] = 101.0
        row["next_close"] = 100.0
        row["next_return"] = 100.0 / 101.0 - 1.0
        row["next_direction"] = "DOWN"
        frame = pd.DataFrame([row])
        strategy = PriceActionNext5Strategy()
        with patch.object(strategy, "frame", return_value=frame):
            signals, summary = backtest_price_action(pd.DataFrame(), strategy, days=1)
        self.assertEqual(len(signals), 1)
        self.assertTrue(bool(signals.iloc[0]["won"]))
        self.assertEqual(signals.iloc[0]["next_direction"], "DOWN")
        self.assertEqual(summary["signals"], 1)
        self.assertEqual(summary["hit_rate"], 1.0)

    def test_cli_help(self) -> None:
        runner = CliRunner()
        for args in (["price-action", "--help"], ["price-action", "backtest", "--help"]):
            result = runner.invoke(app, args)
            self.assertEqual(result.exit_code, 0, result.output)


if __name__ == "__main__":
    unittest.main()
