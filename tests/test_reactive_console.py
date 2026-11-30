import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from predict.reactive_console.config import (
    ConfigConflict,
    load_config_document,
    read_config_history,
    save_config_document,
)
from predict.reactive_console.stats import (
    filter_trades,
    format_stats_brief,
    load_trades,
    max_drawdown,
    overall_stats,
    summarize_trades,
)


def _payload(stake: float = 10.0) -> dict:
    return {
        "strategies": [
            {
                "name": "btc-15m",
                "symbol": "BTC",
                "horizon_min": 15,
                "enabled": True,
                "live": False,
                "stake_usd": stake,
                "kind": "v38",
                "custom_rule": {"hours": [1, 2], "scale": 0.5},
            }
        ]
    }


class ReactiveConfigTests(unittest.TestCase):
    def test_save_preserves_custom_fields_and_appends_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(json.dumps(_payload()), encoding="utf-8")
            document = load_config_document(path)
            updated = _payload(25)
            updated["strategies"][0]["enabled"] = False
            result = save_config_document(
                path,
                updated,
                expected_fingerprint=document.fingerprint,
                reason="降低频率",
            )
            self.assertEqual(result.document.strategies[0]["stake_usd"], 25)
            self.assertEqual(
                result.document.strategies[0]["custom_rule"],
                {"hours": [1, 2], "scale": 0.5},
            )
            self.assertEqual(list(result.changes), ["btc-15m"])
            history = read_config_history(path)
            self.assertEqual(history[0]["reason"], "降低频率")
            self.assertEqual(history[0]["source"], "streamlit")

    def test_concurrent_file_change_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(json.dumps(_payload()), encoding="utf-8")
            document = load_config_document(path)
            path.write_text(json.dumps(_payload(30)), encoding="utf-8")
            with self.assertRaises(ConfigConflict):
                save_config_document(
                    path,
                    _payload(50),
                    expected_fingerprint=document.fingerprint,
                )
            self.assertEqual(load_config_document(path).strategies[0]["stake_usd"], 30)

    def test_invalid_payload_never_touches_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            original = json.dumps(_payload())
            path.write_text(original, encoding="utf-8")
            document = load_config_document(path)
            with self.assertRaises(ValueError):
                save_config_document(
                    path,
                    _payload(0),
                    expected_fingerprint=document.fingerprint,
                )
            self.assertEqual(path.read_text(encoding="utf-8"), original)

    def test_notification_config_is_saved_and_audited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(json.dumps(_payload()), encoding="utf-8")
            document = load_config_document(path)
            payload = json.loads(json.dumps(document.payload))
            payload["notifications"] = {
                "enabled": False,
                "digest_minutes": 60,
                "no_order": False,
            }
            result = save_config_document(
                path, payload, expected_fingerprint=document.fingerprint, reason="减少推送"
            )
            self.assertEqual(list(result.changes), ["notifications"])
            self.assertEqual(result.document.payload["notifications"]["digest_minutes"], 60)
            self.assertEqual(read_config_history(path)[0]["reason"], "减少推送")

    def test_noop_does_not_add_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strategies.json"
            path.write_text(json.dumps(_payload()), encoding="utf-8")
            document = load_config_document(path)
            result = save_config_document(
                path,
                document.payload,
                expected_fingerprint=document.fingerprint,
            )
            self.assertEqual(result.changes, {})
            self.assertEqual(read_config_history(path), [])


class ReactiveStatsTests(unittest.TestCase):
    def _paper_db(self, path: Path) -> None:
        con = sqlite3.connect(path)
        con.executescript(
            """
            CREATE TABLE taker_trades (
                strategy_name TEXT, run_tag TEXT, symbol TEXT, horizon_min INTEGER,
                slug TEXT, side TEXT, fill_ts REAL, trigger_ts REAL,
                exit_pnl_usd REAL, hold_pnl_usd REAL, fill_cost_usd REAL, settled INTEGER,
                fill_px_1200ms REAL, ask_t0 REAL, ev_t0 REAL, exit_ts REAL, exit_reason TEXT
            );
            CREATE TABLE maker_orders (
                strategy_name TEXT, run_tag TEXT, symbol TEXT, horizon_min INTEGER,
                slug TEXT, side TEXT, done_ts REAL, post_ts REAL, exit_pnl_usd REAL,
                hold_pnl_usd REAL, notional_usd REAL, status TEXT, settled INTEGER, limit_px REAL
            );
            CREATE TABLE strategy_settlements (
                strategy_name TEXT, strategy_kind TEXT, symbol TEXT, horizon_min INTEGER,
                slug TEXT, run_tag TEXT, settled_ts REAL, net_pnl_usdc REAL,
                total_usdc_spent REAL, fills_count INTEGER
            );
            CREATE TABLE shadow_trades (
                strategy_name TEXT, kind TEXT, symbol TEXT, horizon_min INTEGER,
                slug TEXT, side TEXT, run_tag TEXT, fill_ts REAL, trigger_ts REAL,
                hold_pnl_usd REAL, fill_cost_usd REAL, settled INTEGER
            );
            """
        )
        con.execute(
            "INSERT INTO taker_trades VALUES "
            "('btc-15m','v1','BTC',15,'t1','UP',1000,900,NULL,4,10,1,"
            "0.56,0.55,0.02,NULL,NULL)"
        )
        con.execute(
            "INSERT INTO maker_orders VALUES "
            "('btc-15m','v1','BTC',15,'m1','DOWN',2000,1900,NULL,-2,10,'FILLED',1,0.54)"
        )
        con.execute(
            "INSERT INTO strategy_settlements VALUES "
            "('almach-btc-5m','almach','BTC',5,'p1','v1',3000,3,20,2)"
        )
        con.execute(
            "INSERT INTO shadow_trades VALUES "
            "('almach-btc-5m','almach','BTC',5,'s1','UP','v1',4000,3900,100,10,1)"
        )
        con.commit()
        con.close()

    def test_paper_sources_are_isolated_and_summarized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.sqlite3"
            self._paper_db(path)
            frame, warnings = load_trades(path, "paper")
            self.assertEqual(warnings, [])
            self.assertEqual(len(frame), 3)
            self.assertAlmostEqual(frame["pnl_usd"].sum(), 5)
            self.assertNotIn("Shadow", set(frame["channel"]))
            with_shadow, _ = load_trades(path, "paper", include_shadow=True)
            self.assertEqual(len(with_shadow), 4)
            self.assertAlmostEqual(with_shadow["pnl_usd"].sum(), 105)

            summary = summarize_trades(frame).set_index("strategy")
            self.assertEqual(summary.loc["btc-15m", "records"], 2)
            self.assertAlmostEqual(summary.loc["btc-15m", "win_rate"], 0.5)
            self.assertAlmostEqual(summary.loc["btc-15m", "pnl_usd"], 2)
            self.assertAlmostEqual(summary.loc["btc-15m", "max_drawdown_usd"], 2)
            self.assertAlmostEqual(summary.loc["almach-btc-5m", "roi"], 0.15)

    def test_time_and_strategy_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.sqlite3"
            self._paper_db(path)
            frame, _ = load_trades(path, "paper")
            filtered = filter_trades(
                frame,
                days=1,
                strategies=["btc-15m"],
                now_ts=1000 + 86400,
            )
            self.assertEqual(list(filtered["slug"]), ["t1", "m1"])
            self.assertAlmostEqual(max_drawdown(frame["pnl_usd"]), 2)

    def test_telegram_brief_uses_the_console_kpis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.sqlite3"
            self._paper_db(path)
            frame, _ = load_trades(path, "paper")
            stats = overall_stats(frame)
            self.assertEqual(stats["records"], 3)
            self.assertAlmostEqual(float(stats["pnl_usd"]), 5.0)
            self.assertAlmostEqual(float(stats["spent_usd"]), 40.0)
            self.assertAlmostEqual(float(stats["win_rate"]), 2 / 3)
            self.assertAlmostEqual(float(stats["roi"]), 0.125)
            self.assertAlmostEqual(float(stats["max_drawdown_usd"]), 2.0)
            self.assertEqual(
                format_stats_brief(frame, "🧪 纸盘"),
                [
                    "🧪 纸盘近30天 · 净 PnL $+5.00 · 结算 3",
                    "胜率 66.7% · 投入 $40.00 · ROI +12.50% · 最大回撤 $2.00",
                ],
            )

    def test_live_taker_and_portfolio_use_same_normalized_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.sqlite3"
            con = sqlite3.connect(path)
            con.executescript(
                """
                CREATE TABLE live_orders (
                    slug TEXT, symbol TEXT, side TEXT, start_epoch INTEGER, end_epoch INTEGER,
                    status TEXT, settled_at TEXT, realized_pnl_usdc REAL, filled_usdc REAL
                );
                CREATE TABLE strategy_live_settlements (
                    strategy_name TEXT, strategy_kind TEXT, symbol TEXT, horizon_min INTEGER,
                    slug TEXT, run_tag TEXT, settled_ts REAL, net_pnl_usdc REAL,
                    total_usdc_spent REAL, fills_count INTEGER
                );
                """
            )
            con.execute(
                "INSERT INTO live_orders VALUES "
                "('l1','ETH','YES',0,900,'filled','1970-01-01T01:00:00Z',5,10)"
            )
            con.execute(
                "INSERT INTO strategy_live_settlements VALUES "
                "('almach-eth-15m','almach','ETH',15,'l2','v1',4000,-3,20,1)"
            )
            con.commit()
            con.close()
            frame, warnings = load_trades(path, "live")
            self.assertEqual(warnings, [])
            self.assertEqual(set(frame["strategy"]), {"eth-15m", "almach-eth-15m"})
            self.assertAlmostEqual(frame["pnl_usd"].sum(), 2)
            self.assertEqual(frame["settled_at"].dt.tz is not None, True)

    def test_missing_database_is_not_created(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.sqlite3"
            frame, warnings = load_trades(path, "paper")
            self.assertTrue(frame.empty)
            self.assertTrue(warnings)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
