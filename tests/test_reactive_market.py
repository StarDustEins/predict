import sqlite3
import tempfile
import unittest
from pathlib import Path

from predict.reactive_console.market import (
    attach_spot_prices,
    load_decisions,
    load_market_windows,
    load_price_series,
    load_strategy_log,
    resample_candles,
)


class MarketReplayTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "paper.sqlite3"
        con = sqlite3.connect(self.path)
        con.executescript(
            """
            CREATE TABLE decision_tape (
                ts REAL, slug TEXT, symbol TEXT, horizon_min INTEGER, spot_now REAL,
                p_model REAL, p_mm REAL, yes_bid REAL, yes_ask REAL
            );
            CREATE TABLE taker_trades (
                strategy_name TEXT, symbol TEXT, horizon_min INTEGER, slug TEXT,
                trigger_ts REAL, fill_px_1200ms REAL, ask_t0 REAL, ev_t0 REAL,
                side TEXT, exit_ts REAL, exit_reason TEXT
            );
            CREATE TABLE maker_orders (
                strategy_name TEXT, symbol TEXT, horizon_min INTEGER, slug TEXT,
                post_ts REAL, done_ts REAL, status TEXT, limit_px REAL,
                notional_usd REAL, side TEXT
            );
            CREATE TABLE strategy_fills (
                ts REAL, role TEXT, tag TEXT, side TEXT, price REAL, shares REAL,
                usdc_cost REAL, slug TEXT, strategy_name TEXT
            );
            CREATE TABLE window_forecasts (
                slug TEXT, traded INTEGER, recorded_ts REAL, pred_side TEXT,
                block_reason TEXT, p_model REAL, ev REAL
            );
            """
        )
        rows = [
            (1000 + i, "w1", "BTC", 15, 100 + i % 3, 0.61, 0.58, 0.55, 0.56)
            for i in range(10)
        ]
        con.executemany("INSERT INTO decision_tape VALUES (?,?,?,?,?,?,?,?,?)", rows)
        con.execute(
            "INSERT INTO taker_trades VALUES "
            "('btc-15m','BTC',15,'w1',1003,0.56,0.55,0.02,'UP',NULL,NULL)"
        )
        con.execute(
            "INSERT INTO maker_orders VALUES "
            "('btc-15m','BTC',15,'w1',1004,1006,'FILLED',0.54,10,'UP')"
        )
        con.execute(
            "INSERT INTO strategy_fills VALUES "
            "(1005,'MAKER','fav','DOWN',0.7,10,7,'w2','almach-btc-5m')"
        )
        con.execute(
            "INSERT INTO window_forecasts VALUES ('w3',0,1008,'DOWN','EV 不足',0.58,-0.01)"
        )
        con.commit()
        con.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_windows_prices_and_candles(self) -> None:
        windows = load_market_windows(self.path, "BTC", 15)
        self.assertEqual(list(windows["slug"]), ["w1"])
        prices = load_price_series(self.path, "w1")
        self.assertEqual(len(prices), 10)
        candles = resample_candles(prices, "5s")
        self.assertEqual(len(candles), 2)
        self.assertEqual(candles.iloc[0]["open"], 100)
        self.assertEqual(candles.iloc[0]["high"], 102)
        self.assertEqual(candles.iloc[0]["ticks"], 5)

    def test_taker_and_maker_decisions_have_spot_markers(self) -> None:
        decisions, warnings = load_decisions(self.path, "paper", "btc-15m", "v38", "w1")
        self.assertEqual(warnings, [])
        self.assertEqual(
            list(decisions["event"]), ["Taker 信号", "Maker 挂单", "Maker 成交"]
        )
        plotted = attach_spot_prices(decisions, load_price_series(self.path, "w1"))
        self.assertTrue(plotted["spot_now"].notna().all())

    def test_legacy_ledgers_without_optional_decision_columns(self) -> None:
        path = Path(self.tmp.name) / "legacy.sqlite3"
        con = sqlite3.connect(path)
        con.executescript(
            """
            CREATE TABLE taker_trades (
                strategy_name TEXT, symbol TEXT, horizon_min INTEGER,
                slug TEXT, side TEXT, trigger_ts REAL
            );
            CREATE TABLE maker_orders (
                strategy_name TEXT, symbol TEXT, horizon_min INTEGER, slug TEXT,
                side TEXT, post_ts REAL, done_ts REAL, status TEXT, notional_usd REAL
            );
            INSERT INTO taker_trades VALUES ('btc-15m','BTC',15,'w1','UP',1003);
            INSERT INTO maker_orders VALUES
                ('btc-15m','BTC',15,'w1','UP',1004,1006,'FILLED',10);
            """
        )
        con.close()
        decisions, warnings = load_decisions(path, "paper", "btc-15m", "v38", "w1")
        self.assertEqual(warnings, [])
        self.assertEqual(
            list(decisions["event"]), ["Taker 信号", "Maker 挂单", "Maker 成交"]
        )
        self.assertEqual(decisions.iloc[0]["detail"], "价格 — · EV —")

    def test_portfolio_and_no_order_decisions(self) -> None:
        portfolio, _ = load_decisions(
            self.path, "paper", "almach-btc-5m", "almach", "w2"
        )
        self.assertEqual(portfolio.iloc[0]["event"], "Maker 成交")
        skipped, _ = load_decisions(self.path, "paper", "btc-15m", "v38", "w3")
        self.assertEqual(skipped.iloc[0]["category"], "跳过")
        self.assertEqual(skipped.iloc[0]["detail"], "EV 不足")
    def test_strategy_log_merges_recent_events_across_windows(self) -> None:
        events, warnings = load_strategy_log(self.path, "paper", "btc-15m", "v38", limit=10)
        self.assertEqual(warnings, [])
        self.assertEqual(
            [row["event"] for row in events],
            ["Maker 成交", "Maker 挂单", "Taker 信号"],
        )
        self.assertTrue(all(row["slug"] == "w1" for row in events))
        portfolio, _ = load_strategy_log(self.path, "paper", "almach-btc-5m", "almach")
        self.assertEqual(portfolio[0]["event"], "Maker 成交")
        self.assertEqual(portfolio[0]["category"], "Maker")


if __name__ == "__main__":
    unittest.main()
