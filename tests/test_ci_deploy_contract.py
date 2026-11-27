"""Contract tests for CI/CD: deploy bundle contents and CLI entrypoints.

Uses a synthetic repo root so the suite also passes on clean CI runners
(without local ``data/`` model artifacts).
"""

from __future__ import annotations

import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from predict.ops import deploy_inplay_shadow, deploy_live


class DeployBundleTests(unittest.TestCase):
    def _make_root(self, root: Path, *, with_models: bool = True) -> None:
        (root / "pyproject.toml").write_text("[project]\nname='predict'\n", encoding="utf-8")
        (root / "uv.lock").write_text("", encoding="utf-8")
        (root / ".env").write_text("POLYMARKET_PRIVATE_KEY=secret\n", encoding="utf-8")
        pkg = root / "predict" / "core"
        pkg.mkdir(parents=True)
        (pkg / "util.py").write_text("X = 1\n", encoding="utf-8")
        (root / "predict" / "__init__.py").write_text("", encoding="utf-8")
        cache = root / "predict" / "core" / "__pycache__"
        cache.mkdir()
        (cache / "util.cpython-311.pyc").write_bytes(b"\x00")
        (root / "predict" / "core" / "local.pyc").write_bytes(b"\x00")
        if with_models:
            (root / "data").mkdir()
            (root / "data" / "inplay_tail_eth_model.json").write_text(
                '{"version": 1}', encoding="utf-8"
            )
            for prof in deploy_live.default_service_profiles():
                sym = prof.symbol.lower()
                (root / "data" / f"preopen_alpha_{sym}_model.json").write_text(
                    '{"version": 7}', encoding="utf-8"
                )

    def _bundle_names(self, root: Path) -> list[str]:
        with patch.object(deploy_live, "ROOT", root):
            payload = deploy_live.build_bundle()
        with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
            return tar.getnames()

    def test_bundle_contains_code_and_models_but_no_secrets_or_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_root(root)
            names = self._bundle_names(root)

            self.assertIn("pyproject.toml", names)
            self.assertIn("uv.lock", names)
            self.assertIn("predict/core/util.py", names)
            self.assertIn("data/inplay_tail_eth_model.json", names)
            for prof in deploy_live.default_service_profiles():
                sym = prof.symbol.lower()
                self.assertIn(f"data/preopen_alpha_{sym}_model.json", names)

            # 凭证与缓存绝不进入部署包
            self.assertNotIn(".env", names)
            self.assertFalse(any("__pycache__" in n for n in names))
            self.assertFalse(any(n.endswith((".pyc", ".pyo")) for n in names))

    def test_inplay_bundle_excludes_secrets_and_recursive_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_root(root)
            with patch.object(deploy_inplay_shadow, "ROOT", root):
                payload = deploy_inplay_shadow.build_inplay_bundle()
            with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tar:
                names = tar.getnames()

            self.assertIn("data/inplay_tail_eth_model.json", names)
            self.assertIn("predict/core/util.py", names)
            self.assertNotIn(".env", names)
            self.assertFalse(any("__pycache__" in n for n in names))
            self.assertFalse(any(n.endswith((".pyc", ".pyo")) for n in names))

    def test_bundle_fails_fast_when_model_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_root(root, with_models=False)
            with self.assertRaises(FileNotFoundError):
                self._bundle_names(root)


class UnifiedServiceDeployTests(unittest.TestCase):
    def test_one_launchagent_runs_preopen_and_all_inplay_symbols(self) -> None:
        args = deploy_live._program_args_for_service(
            deploy_live.default_service_profiles(),
            telegram=True,
            telegram_include_skips=False,
        )
        self.assertEqual(args.count("--execute"), 1)
        self.assertIn("--inplay-shadow", args)
        self.assertIn("--inplay-maker-shadow", args)
        self.assertIn("--no-inplay-module-a", args)
        self.assertEqual(
            args[args.index("--inplay-symbols") + 1],
            "ETH,BTC,SOL,XRP,BNB,HYPE,DOGE",
        )
        self.assertEqual(args[args.index("--strategies") + 1], "eth-5min,btc-5min")

    def test_cutover_disables_old_shadow_and_merges_ledger(self) -> None:
        import inspect

        source = inspect.getsource(deploy_live.safe_stop_legacy_and_start_live)
        self.assertIn("'disable'", source)
        self.assertIn("OLD_SHADOW_LABEL", source)
        self.assertIn("merge_inplay_ledgers", source)
        self.assertIn("backup_dir=live_root", source)


class CliEntrypointTests(unittest.TestCase):
    def test_console_entrypoint_and_serve_module_resolve(self) -> None:
        from predict.cli import main
        from predict.cli import serve as serve_cli

        self.assertTrue(callable(main))
        self.assertTrue(hasattr(serve_cli, "serve_live_cmd"))


if __name__ == "__main__":
    unittest.main()
