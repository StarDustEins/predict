"""Unit tests for hot-reloadable runtime_config validation, live application, and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from typer.testing import CliRunner

from predict.cli import app
from predict.core.runtime_config import (
    coerce_param_value,
    load_runtime_config_file,
    remote_live_dir_for,
    save_runtime_config_file,
    validate_overrides,
)
from predict.strategies.preopen_alpha.live import (
    LiveOrderExecutor,
    LiveOrderStore,
    PreOpenLiveRunner,
)
from predict.strategies.preopen_alpha.paper import PreOpenPaperRunner
from tests.model_stubs import patch_preopen_model_load


class RuntimeConfigTests(unittest.TestCase):
    def test_validation_bounds_and_cross_invariants(self) -> None:
        self.assertEqual(coerce_param_value("min_ev", "0.035"), 0.035)
        self.assertEqual(coerce_param_value("tilt_weight", "0.85"), 0.85)
        self.assertEqual(coerce_param_value("max_equity_pct", "1.0"), 1.0)
        self.assertEqual(coerce_param_value("confirm_scans", "3"), 3)
        self.assertEqual(coerce_param_value("max_consecutive_losses", "4"), 4)
        self.assertEqual(coerce_param_value("max_same_side_losses", "3"), 3)
        self.assertEqual(coerce_param_value("session_drawdown_limit_usdc", "25"), 25.0)
        self.assertEqual(coerce_param_value("rolling_24h_loss_limit_usdc", "50"), 50.0)
        self.assertEqual(coerce_param_value("accepting_new", "false"), False)
        self.assertEqual(coerce_param_value("enabled_symbols", "eth, btc, eth"), ["ETH", "BTC"])
        self.assertEqual(remote_live_dir_for("eth-5min"), remote_live_dir_for("live"))
        self.assertEqual(remote_live_dir_for("btc-5min"), remote_live_dir_for("all"))

        with self.assertRaises(ValueError):
            coerce_param_value("unknown_param", 1)
        with self.assertRaises(ValueError):
            coerce_param_value("max_order_usdc", 500.0)
        with self.assertRaises(ValueError):
            coerce_param_value("min_ev", 0.0)
        with self.assertRaises(ValueError):
            coerce_param_value("tilt_weight", 2.5)
        with self.assertRaises(ValueError):
            validate_overrides(
                {"min_ask": 0.45, "max_ask": 0.50, "min_stake_mult": 1.4, "max_stake_mult": 1.0}
            )
        with self.assertRaises(ValueError):
            validate_overrides({"trigger_secs": 20.0, "early_confirm_cutoff_secs": 25.0})

    def test_runner_hot_reload_apply_malformed_fallback_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            with patch_preopen_model_load():
                runner = PreOpenPaperRunner(
                    symbols=["ETH", "BTC"],
                    data_dir=data_dir,
                    duration_hours=1.0,
                    stake_usdc=10.0,
                    min_ev=0.02,
                    confirm_scans=2,
                )
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.02)
            self.assertEqual(runner.strategies["BTC"].tick_buffer, 0.01)
            self.assertEqual(runner.strategies["ETH"].tilt_weight, 1.0)
            self.assertEqual(runner.enabled_symbols, {"ETH", "BTC"})

            # 1) Apply valid hot-reload override
            cfg_path = data_dir / "runtime_config.json"
            save_runtime_config_file(
                cfg_path,
                {
                    "min_ev": 0.03,
                    "tick_buffer": 0.03,
                    "tilt_weight": 0.85,
                    "confirm_scans": 3,
                    "enabled_symbols": ["ETH"],
                    "accepting_new": False,
                },
                reason="tighten EV and pause BTC",
                updated_by="agent",
            )
            self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.03)
            self.assertEqual(runner.strategies["BTC"].tick_buffer, 0.03)
            self.assertEqual(runner.strategies["ETH"].tilt_weight, 0.85)
            self.assertEqual(runner.confirm_scans, 3)
            self.assertEqual(runner.enabled_symbols, {"ETH"})
            self.assertFalse(runner.accepting_new)
            self.assertTrue((data_dir / "runtime_config_history.jsonl").exists())

            # 2) Malformed JSON must not overwrite current valid params
            cfg_path.write_text("{broken json", encoding="utf-8")
            self.assertFalse(runner.maybe_reload_runtime_config(notify=False))
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.03)
            self.assertEqual(runner.strategies["ETH"].tilt_weight, 0.85)
            self.assertEqual(runner.confirm_scans, 3)

            # 3) Reset overrides restores exact launch defaults
            save_runtime_config_file(cfg_path, {}, reason="reset", updated_by="agent")
            self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.02)
            self.assertEqual(runner.strategies["BTC"].tick_buffer, 0.01)
            self.assertEqual(runner.strategies["ETH"].tilt_weight, 1.0)
            self.assertEqual(runner.confirm_scans, 2)
            self.assertEqual(runner.enabled_symbols, {"ETH", "BTC"})
            self.assertTrue(runner.accepting_new)

    def test_live_executor_runtime_defaults_and_stake_sync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = LiveOrderStore(Path(tmp) / "live.sqlite3")
            try:
                ex = LiveOrderExecutor(trader=object(), ledger=ledger)  # type: ignore[arg-type]
                runner = PreOpenLiveRunner.__new__(PreOpenLiveRunner)
                runner.live_mode = True
                runner.executor = ex
                runner.auto_redeem = True
                runner.accepting_new = True
                runner.symbols = ["ETH", "BTC"]
                runner.enabled_symbols = {"ETH", "BTC"}
                defaults = runner._extra_runtime_defaults()
                self.assertEqual(defaults["base_stake_usdc"], 10.0)
                self.assertEqual(defaults["sizing_mode"], "fixed")
                self.assertEqual(defaults["max_order_usdc"], 10.0)
                runner._apply_extra_runtime_overrides({"stake_usdc": 10.0, "max_order_usdc": 10.0})
                self.assertEqual(ex.fixed_stake_usdc, 10.0)
            finally:
                ledger.close()

    def test_cli_config_schema_set_show_reset_local(self) -> None:
        cli = CliRunner()
        r_schema = cli.invoke(app, ["config", "schema"])
        self.assertEqual(r_schema.exit_code, 0)
        self.assertIn("min_ev", r_schema.output)
        self.assertIn("tick_buffer", r_schema.output)

        with tempfile.TemporaryDirectory() as tmp:
            r_set = cli.invoke(
                app,
                [
                    "config",
                    "set",
                    "min_ev=0.03",
                    "enabled_symbols=ETH",
                    "--reason",
                    "unit test",
                    "--data-dir",
                    tmp,
                ],
            )
            self.assertEqual(r_set.exit_code, 0, r_set.output)
            loaded = load_runtime_config_file(Path(tmp) / "runtime_config.json")
            self.assertEqual(loaded["overrides"]["min_ev"], 0.03)
            self.assertEqual(loaded["overrides"]["enabled_symbols"], ["ETH"])

            r_show = cli.invoke(app, ["config", "show", "--data-dir", tmp, "--raw"])
            self.assertEqual(r_show.exit_code, 0, r_show.output)
            parsed = json.loads(r_show.output)
            self.assertEqual(parsed["config"]["overrides"]["min_ev"], 0.03)

            r_reset = cli.invoke(app, ["config", "reset", "--all", "--data-dir", tmp])
            self.assertEqual(r_reset.exit_code, 0, r_reset.output)
            loaded2 = load_runtime_config_file(Path(tmp) / "runtime_config.json")
            self.assertEqual(loaded2["overrides"], {})


if __name__ == "__main__":
    unittest.main()
