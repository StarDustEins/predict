"""Tests for per-strategy runtime overrides and the FastAPI control plane."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from predict.api import create_app
from predict.core.runtime_config import (
    normalize_strategy_symbol,
    save_runtime_config_file,
    validate_strategy_overrides,
)
from predict.strategies.preopen_alpha.paper import PreOpenPaperRunner
from tests.model_stubs import patch_preopen_model_load

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _make_runner(data_dir: Path) -> PreOpenPaperRunner:
    with patch_preopen_model_load():
        return PreOpenPaperRunner(
            symbols=["ETH", "BTC"],
            data_dir=data_dir,
            duration_hours=1.0,
            stake_usdc=10.0,
            min_ev=0.02,
            confirm_scans=2,
        )


class StrategyOverrideTests(unittest.TestCase):
    def test_normalize_and_validate_strategy_overrides(self) -> None:
        self.assertEqual(normalize_strategy_symbol("eth-5min"), "ETH")
        self.assertEqual(normalize_strategy_symbol("BTC"), "BTC")
        self.assertEqual(normalize_strategy_symbol("btc"), "BTC")
        self.assertEqual(normalize_strategy_symbol("sol-5min"), "SOL")
        with self.assertRaises(ValueError):
            normalize_strategy_symbol("ada-5min")

        clean = validate_strategy_overrides(
            {"eth-5min": {"enabled": "false", "stake_usdc": "5", "min_ev": 0.04}}
        )
        self.assertEqual(clean, {"ETH": {"enabled": False, "stake_usdc": 5.0, "min_ev": 0.04}})
        with self.assertRaises(ValueError):
            validate_strategy_overrides({"eth": {"unknown_param": 1}})
        with self.assertRaises(ValueError):
            validate_strategy_overrides({"eth": {"min_ask": 0.60, "max_ask": 0.50}})
        with self.assertRaises(ValueError):
            validate_strategy_overrides({"eth": {"stake_usdc": 999}})

    def test_runner_applies_strategy_overrides_and_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            runner = _make_runner(data_dir)
            self.assertEqual(runner.strategies["BTC"].fixed_stake_usdc, 10.0)
            self.assertEqual(runner.enabled_symbols, {"ETH", "BTC"})

            save_runtime_config_file(
                data_dir / "runtime_config.json",
                {},
                strategy_overrides={
                    "btc-5min": {"enabled": False, "stake_usdc": 5.0, "min_ev": 0.06},
                    "eth-5min": {"max_ask": 0.60},
                },
                reason="api test",
                updated_by="test",
            )
            self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
            self.assertEqual(runner.enabled_symbols, {"ETH"})
            self.assertEqual(runner.enabled_strategies, ["eth-5min"])
            self.assertEqual(runner.strategies["BTC"].fixed_stake_usdc, 5.0)
            self.assertEqual(runner.strategies["BTC"].min_ev, 0.06)
            self.assertEqual(runner.strategies["ETH"].max_ask, 0.60)
            # 未覆盖的 ETH 参数保持 profile 默认
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.02)

            # 清除覆盖后恢复 profile 默认
            save_runtime_config_file(
                data_dir / "runtime_config.json", {}, strategy_overrides={}, reason="clear"
            )
            self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
            self.assertEqual(runner.enabled_symbols, {"ETH", "BTC"})
            self.assertEqual(runner.strategies["BTC"].fixed_stake_usdc, 10.0)


class ApiServerTests(unittest.TestCase):
    def test_auth_and_health(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_runner(Path(tmp))
            client = TestClient(create_app(runner, token=TOKEN))
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/status").status_code, 401)
            self.assertEqual(
                client.get("/status", headers={"Authorization": "Bearer wrong"}).status_code, 401
            )
            resp = client.get("/status", headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["mode"], "paper_readonly")

    def test_strategy_toggle_stake_and_params_via_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            runner = _make_runner(data_dir)
            client = TestClient(create_app(runner, token=TOKEN))

            resp = client.get("/strategies", headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            ids = {s["strategy_id"] for s in resp.json()["strategies"]}
            self.assertEqual(ids, {"eth-5min", "btc-5min"})

            # 单独关闭 BTC
            resp = client.patch("/strategies/btc-5min", json={"enabled": False}, headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            self.assertFalse(resp.json()["enabled"])
            self.assertEqual(runner.enabled_symbols, {"ETH"})

            # 独立下注额 + min_ev
            resp = client.patch(
                "/strategies/eth-5min",
                json={"stake_usdc": 6.0, "min_ev": 0.05},
                headers=AUTH,
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(runner.strategies["ETH"].fixed_stake_usdc, 6.0)
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.05)
            # BTC 不受影响
            self.assertEqual(runner.strategies["BTC"].fixed_stake_usdc, 10.0)

            # 越界参数被拒绝且不生效
            resp = client.patch("/strategies/eth-5min", json={"stake_usdc": 999}, headers=AUTH)
            self.assertEqual(resp.status_code, 422)
            self.assertEqual(runner.strategies["ETH"].fixed_stake_usdc, 6.0)

            # 全局参数热调整
            resp = client.patch("/params", json={"overrides": {"max_ask": 0.62}}, headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(runner.max_ask, 0.62)

            resp = client.get("/params", headers=AUTH)
            self.assertEqual(resp.json()["overrides"], {"max_ask": 0.62})

            # 清除 ETH 覆盖 → 恢复 profile 默认；BTC 关闭状态保留
            resp = client.delete("/strategies/eth-5min/overrides", headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(runner.strategies["ETH"].fixed_stake_usdc, 10.0)
            self.assertEqual(runner.strategies["ETH"].min_ev, 0.02)
            self.assertEqual(runner.enabled_symbols, {"ETH"})

            # 重新开启 BTC
            resp = client.patch("/strategies/btc-5min", json={"enabled": True}, headers=AUTH)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(runner.enabled_symbols, {"ETH", "BTC"})

            # 未知策略 404；模拟盘无实盘账本 400
            self.assertEqual(client.get("/strategies/sol-5min", headers=AUTH).status_code, 404)
            self.assertEqual(client.get("/orders", headers=AUTH).status_code, 400)

    def test_paper_mode_without_token_allows_local_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_runner(Path(tmp))
            client = TestClient(create_app(runner))
            self.assertEqual(client.get("/strategies").status_code, 200)
            resp = client.patch("/strategies/btc-5min", json={"enabled": False})
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(runner.enabled_symbols, {"ETH"})


class ServeCliGuardTests(unittest.TestCase):
    def test_non_loopback_requires_token_and_env_resolution(self) -> None:
        from typer.testing import CliRunner

        from predict.cli.serve import _is_loopback, _resolve_api_token, app

        self.assertTrue(_is_loopback("127.0.0.1"))
        self.assertTrue(_is_loopback("localhost"))
        self.assertTrue(_is_loopback("::1"))
        self.assertFalse(_is_loopback("0.0.0.0"))

        # 非本机绑定且无 token → 安全拒绝（在服务启动前拦截）
        result = CliRunner().invoke(
            app, ["--host", "0.0.0.0"], env={"PREDICT_API_TOKEN": ""}
        )
        self.assertEqual(result.exit_code, 2)
        self.assertIn("安全拒绝", result.output)

        # token 解析优先级：显式参数 > 环境变量
        self.assertEqual(_resolve_api_token("explicit"), "explicit")
        self.assertIsNone(_resolve_api_token("  "))

    def test_serve_live_forwards_execution_and_risk_parity(self) -> None:
        from unittest.mock import patch

        from typer.testing import CliRunner

        from predict.cli.serve import app

        args = [
            "--execute", "--yes", "--duration-hours", "0", "--stake", "5",
            "--sizing-mode", "fixed", "--min-stake-mult", "1", "--max-stake-mult", "1",
            "--max-order-usdc", "10", "--max-equity-pct", "1", "--daily-loss-limit", "20",
            "--min-cash-reserve", "2", "--order-type", "FAK", "--max-same-side-losses", "3",
            "--trigger-secs", "15", "--early-cutoff-secs", "8", "--scan-interval", "1",
            "--confirm-scans", "2", "--instant-ev", "0.045", "--no-auto-redeem",
        ]
        with patch("predict.strategies.preopen_alpha.live.report.serve_main") as serve_main:
            result = CliRunner().invoke(app, args)
        self.assertEqual(result.exit_code, 0, result.output)
        argv = serve_main.call_args.args[0]
        for flag, value in (
            ("--stake", "5.0"), ("--daily-loss-limit", "20.0"),
            ("--min-cash-reserve", "2.0"), ("--max-same-side-losses", "3"),
            ("--duration-hours", "0.0"), ("--order-type", "FAK"),
        ):
            self.assertEqual(argv[argv.index(flag) + 1], value)
        for flag in ("--execute", "--yes", "--no-auto-redeem"):
            self.assertIn(flag, argv)
        self.assertEqual(serve_main.call_args.kwargs["host"], "127.0.0.1")

    def test_serve_probe_is_read_only_and_rejects_execute(self) -> None:
        from unittest.mock import patch

        from typer.testing import CliRunner

        from predict.cli.serve import app

        with patch("predict.strategies.preopen_alpha.live.report.serve_main") as serve_main:
            result = CliRunner().invoke(app, ["--probe", "--probe-secs", "30"])
        self.assertEqual(result.exit_code, 0, result.output)
        argv = serve_main.call_args.args[0]
        self.assertIn("--probe", argv)
        self.assertEqual(argv[argv.index("--probe-secs") + 1], "30.0")
        self.assertNotIn("--execute", argv)
        self.assertNotIn("--yes", argv)

        result = CliRunner().invoke(app, ["--probe", "--execute", "--yes"])
        self.assertNotEqual(result.exit_code, 0)

    def test_live_service_api_import_targets_top_level_package(self) -> None:
        import importlib

        import predict.strategies.preopen_alpha.live.report as live_report

        module = importlib.import_module("....api", live_report.__package__)
        self.assertEqual(module.__name__, "predict.api")
        self.assertTrue(callable(module.run_api_server))


if __name__ == "__main__":
    unittest.main()
