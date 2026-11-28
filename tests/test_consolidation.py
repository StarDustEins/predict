"""Contracts for the single-process PreOpen + seven-symbol InPlay service."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from predict.api import create_app
from predict.core.notify import format_status_card
from predict.core.runtime_config import save_runtime_config_file
from predict.core.tg_bot import TelegramCommandBot
from predict.ops.consolidate import merge_inplay_ledgers
from predict.strategies.preopen_alpha.paper import PreOpenPaperRunner
from predict.strategies.preopen_alpha.paper.market import LiveBook, MarketMeta
from predict.strategies.preopen_alpha.paper.store import PaperStore
from predict.strategies.preopen_alpha.profiles import ALL_INPLAY_SYMBOLS
from tests.model_stubs import patch_preopen_model_load


def _make_mixed_runner(data_dir: Path) -> PreOpenPaperRunner:
    with patch_preopen_model_load():
        return PreOpenPaperRunner(
            symbols=list(ALL_INPLAY_SYMBOLS),
            preopen_symbols=["ETH", "BTC"],
            data_dir=data_dir,
            enable_inplay_shadow=True,
            enable_inplay_module_a=False,
            inplay_symbols=list(ALL_INPLAY_SYMBOLS),
            inplay_profile="universal",
            enable_inplay_maker_shadow=True,
        )


def _taker_row(slug: str, symbol: str, *, p_final: float = 0.95) -> dict[str, object]:
    return {
        "slug": slug,
        "symbol": symbol,
        "start_epoch": 1770000000,
        "end_epoch": 1770000300,
        "triggered_at": "2026-11-26T00:04:30Z",
        "secs_left": 30.0,
        "module": "MODULE_B",
        "lead_side": "YES",
        "z_v3": 2.0,
        "z_30m": 0.1,
        "p_cl_gauss": p_final,
        "p_lgbm": p_final,
        "p_final": p_final,
        "snipe_side": "YES",
        "snipe_shares": 10.0,
        "snipe_stake_usdc": 9.5,
        "snipe_avg_price": 0.95,
        "snipe_unit_cost": 0.95,
        "fee_rate": 0.0,
        "feature_us": 10.0,
        "lgbm_us": 10.0,
        "total_compute_us": 20.0,
        "payload_json": "{}",
    }


def _maker_row(slug: str, tier: str, symbol: str) -> dict[str, object]:
    return {
        "slug": slug,
        "tier": tier,
        "symbol": symbol,
        "start_epoch": 1770000000,
        "end_epoch": 1770000300,
        "placed_at": "2026-11-26T00:04:10Z",
        "secs_left": 50.0,
        "side": "YES",
        "z_v3": 2.0,
        "p_fair": 0.95,
        "best_bid": 0.89,
        "best_ask": 0.91,
        "limit_price": 0.90,
        "shares": 10.0,
        "stake_usdc": 9.0,
        "fee_rate": 0.0,
        "min_seen_ask": 0.91,
        "payload_json": "{}",
    }


class MixedRunnerTests(unittest.TestCase):
    def test_only_eth_btc_construct_preopen_strategies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_mixed_runner(Path(tmp))
            try:
                self.assertEqual(runner.symbols, list(ALL_INPLAY_SYMBOLS))
                self.assertEqual(runner.preopen_symbols, ["ETH", "BTC"])
                self.assertEqual(set(runner.strategies), {"ETH", "BTC"})
                self.assertEqual(set(runner.models), {"ETH", "BTC"})
                self.assertEqual(set(runner.inplay_engines), set(ALL_INPLAY_SYMBOLS))
                status = runner.build_status_snapshot()
                self.assertEqual(status["preopen_symbols"], ["ETH", "BTC"])
                self.assertEqual(status["inplay_shadow"]["symbols"], list(ALL_INPLAY_SYMBOLS))
            finally:
                runner.store.close()

    def test_shadow_only_switch_stake_and_reset_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            runner = _make_mixed_runner(data_dir)
            try:
                save_runtime_config_file(
                    data_dir / "runtime_config.json",
                    {},
                    strategy_overrides={
                        "sol-5min": {
                            "enabled": False,
                            "stake_usdc": 6.0,
                            "min_ev": 0.055,
                            "min_ask": 0.75,
                            "max_ask": 0.96,
                            "max_spread": 0.06,
                        }
                    },
                    reason="independent SOL controls",
                )
                self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
                sol = runner.inplay_engines["SOL"].config
                self.assertNotIn("SOL", runner.enabled_symbols)
                self.assertEqual(sol.snipe_stake_usdc, 6.0)
                self.assertEqual(sol.max_snipe_usdc, 15.0)
                self.assertEqual(sol.min_ev, 0.055)
                self.assertEqual(sol.max_ask, 0.96)
                self.assertEqual(sol.max_spread, 0.06)
                self.assertTrue(
                    all(c.stake_usdc == 6.0 for c in runner.inplay_maker_configs_by_sym["SOL"])
                )
                self.assertEqual(runner.inplay_engines["ETH"].config.snipe_stake_usdc, 10.0)
                self.assertEqual(runner.strategies["ETH"].fixed_stake_usdc, 10.0)

                save_runtime_config_file(
                    data_dir / "runtime_config.json", {}, strategy_overrides={}, reason="reset"
                )
                self.assertTrue(runner.maybe_reload_runtime_config(notify=False))
                self.assertIn("SOL", runner.enabled_symbols)
                self.assertEqual(runner.inplay_engines["SOL"].config.snipe_stake_usdc, 10.0)
                self.assertEqual(runner.inplay_engines["SOL"].config.min_ev, 0.04)
            finally:
                runner.store.close()

    def test_optional_inplay_spread_default_survives_hot_reload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            runner = PreOpenPaperRunner(
                symbols=["ETH"],
                preopen_symbols=[],
                data_dir=data_dir,
                enable_inplay_shadow=True,
                inplay_only=True,
                inplay_profile="default",
            )
            try:
                self.assertIsNone(runner.inplay_engines["ETH"].config.max_spread)
                save_runtime_config_file(data_dir / "runtime_config.json", {})
                runner.maybe_reload_runtime_config(notify=False)
                self.assertIsNone(runner.inplay_engines["ETH"].config.max_spread)
            finally:
                runner.store.close()

    def test_disabled_symbol_manages_existing_maker_without_new_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_mixed_runner(Path(tmp))
            try:
                epoch = 1770000000
                slug = f"sol-updown-5m-{epoch}"
                self.assertTrue(runner.store.record_inplay_maker(_maker_row(slug, "d5c", "SOL")))
                runner.enabled_symbols.remove("SOL")
                meta = MarketMeta(
                    "SOL",
                    slug,
                    epoch,
                    epoch + 300,
                    "condition-sol",
                    "up-sol",
                    "down-sol",
                    0.01,
                    5.0,
                    0.0,
                )
                runner._update_maker_shadow_tick(
                    sym="SOL",
                    slug=slug,
                    cur_epoch=epoch,
                    secs_left=40.0,
                    meta=meta,
                    up_book=LiveBook(bids={0.89: 100.0}, asks={0.95: 100.0}, updated_ms=1),
                    dn_book=LiveBook(bids={0.05: 100.0}, asks={0.11: 100.0}, updated_ms=1),
                    open_ref=100.0,
                    open_ref_reliable=True,
                    live_eff_px=101.0,
                    known_twap_points=[101.0] * 15,
                    cl_lag_secs=0.2,
                    sig_30m=0.001,
                    live_sig_1m=0.001,
                    extreme_reason="test_reversal",
                    now_mono=100.0,
                    allow_new_placement=False,
                    new_block_reason="symbol_disabled",
                )
                existing = runner.store.get_inplay_maker(slug, tier="d5c")
                self.assertEqual(existing["cancelled"], 1)
                self.assertEqual(existing["cancel_reason"], "test_reversal")
                self.assertIsNone(runner.store.get_inplay_maker(slug, tier="d3c"))
                self.assertIsNone(runner.store.get_inplay_maker(slug, tier="mid"))
            finally:
                runner.store.close()

    def test_shadow_only_api_controls_and_effective_ask_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _make_mixed_runner(Path(tmp))
            try:
                client = TestClient(create_app(runner))
                rows = client.get("/strategies").json()["strategies"]
                self.assertEqual(len(rows), 7)
                sol_view = next(row for row in rows if row["symbol"] == "SOL")
                self.assertEqual(
                    sol_view["capabilities"],
                    {"preopen": False, "inplay_shadow": True, "maker_shadow": True},
                )

                resp = client.patch(
                    "/strategies/sol-5min",
                    json={
                        "enabled": False,
                        "stake_usdc": 6.0,
                        "min_ev": 0.04,
                        "min_ask": 0.75,
                        "max_ask": 0.96,
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertFalse(resp.json()["enabled"])
                self.assertEqual(resp.json()["params"]["stake_usdc"], 6.0)
                self.assertNotIn("SOL", runner.enabled_symbols)
                self.assertEqual(runner.strategies["ETH"].fixed_stake_usdc, 10.0)

                resp = client.patch("/strategies/eth-5min", json={"min_ask": 0.75})
                self.assertEqual(resp.status_code, 422)
                self.assertLess(runner.strategies["ETH"].min_ask, runner.strategies["ETH"].max_ask)

                resp = client.delete("/strategies/sol-5min/overrides")
                self.assertEqual(resp.status_code, 200)
                self.assertIn("SOL", runner.enabled_symbols)
                self.assertEqual(runner.inplay_engines["SOL"].config.snipe_stake_usdc, 10.0)
            finally:
                runner.store.close()


class LedgerConsolidationTests(unittest.TestCase):
    def test_backup_merge_idempotency_and_duplicate_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_path = root / "live.sqlite3"
            source_path = root / "shadow.sqlite3"
            target = PaperStore(target_path)
            source = PaperStore(source_path)
            shared_taker = "eth-updown-5m-1770000000"
            source_taker = "sol-updown-5m-1770000000"
            shared_maker = "btc-updown-5m-1770000000"
            self.assertTrue(
                target.record_inplay_trade(_taker_row(shared_taker, "ETH", p_final=0.91))
            )
            self.assertTrue(
                source.record_inplay_trade(_taker_row(shared_taker, "ETH", p_final=0.92))
            )
            self.assertTrue(source.record_inplay_trade(_taker_row(source_taker, "SOL")))
            self.assertTrue(target.record_inplay_maker(_maker_row(shared_maker, "d5c", "BTC")))
            self.assertTrue(source.record_inplay_maker(_maker_row(shared_maker, "d5c", "BTC")))
            self.assertTrue(source.record_inplay_maker(_maker_row(shared_maker, "d3c", "BTC")))
            target.close()
            source.close()

            result = merge_inplay_ledgers(target_path, source_path, backup_dir=root / "backups")
            self.assertEqual(result["tables"]["inplay_shadow_trades"]["inserted"], 1)
            self.assertEqual(result["tables"]["inplay_shadow_trades"]["target_rows"], 2)
            self.assertEqual(result["tables"]["inplay_maker_shadow"]["inserted"], 1)
            self.assertEqual(result["tables"]["inplay_maker_shadow"]["target_rows"], 2)
            for key in ("target_backup", "source_backup"):
                self.assertTrue(Path(result[key]).is_file())

            conn = sqlite3.connect(target_path)
            try:
                kept = conn.execute(
                    "SELECT p_final FROM inplay_shadow_trades WHERE slug=?", (shared_taker,)
                ).fetchone()[0]
                self.assertEqual(kept, 0.91)
            finally:
                conn.close()
            backup = sqlite3.connect(result["target_backup"])
            try:
                self.assertEqual(
                    backup.execute("SELECT count(*) FROM inplay_shadow_trades").fetchone()[0], 1
                )
            finally:
                backup.close()

            again = merge_inplay_ledgers(target_path, source_path, backup_dir=root / "backups")
            self.assertEqual(again["tables"]["inplay_shadow_trades"]["inserted"], 0)
            self.assertEqual(again["tables"]["inplay_maker_shadow"]["inserted"], 0)

    def test_missing_or_identical_ledgers_fail_before_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = root / "paper.sqlite3"
            PaperStore(db).close()
            with self.assertRaises(ValueError):
                merge_inplay_ledgers(db, db, backup_dir=root / "backups")
            with self.assertRaises(FileNotFoundError):
                merge_inplay_ledgers(db, root / "missing.sqlite3", backup_dir=root / "backups")
            self.assertFalse((root / "backups").exists())


class UnifiedTelegramTests(unittest.TestCase):
    def test_live_card_and_commands_include_shadow_history(self) -> None:
        status = {
            "mode": "real_live",
            "pid": 123,
            "ts": time.time(),
            "accepting_new": False,
            "risk_allowed": True,
            "cash_allowed": False,
            "symbols": list(ALL_INPLAY_SYMBOLS),
            "feeds": {"books_cached": 28},
            "collateral_usdc": 20.0,
            "live_summary": {
                "wins": 2,
                "losses": 1,
                "realized_pnl_usdc": 3.0,
                "utc_daily_pnl_usdc": 1.0,
                "by_symbol": {},
            },
            "inplay_shadow": {"enabled": True, "symbols": list(ALL_INPLAY_SYMBOLS)},
            "summary": {
                "inplay_shadow": {
                    "module_b": {
                        "triggered": 4,
                        "snipe_wins": 3,
                        "snipe_losses": 1,
                        "snipe_pnl": 0.5,
                        "total_pnl": 1.5,
                    }
                },
                "inplay_maker_shadow": {
                    "strict_fills": 2,
                    "rescued_pnl_usdc": 0.75,
                    "by_tier": {
                        "d5c": {
                            "strict_fills": 2,
                            "placed": 3,
                            "strict_wins": 2,
                            "strict_losses": 0,
                            "rescued_pnl_usdc": 0.75,
                        }
                    },
                },
            },
        }
        card = format_status_card(status)
        self.assertIn("⚡ 4笔 +1.50u", card)
        self.assertIn("🎯 2笔 +0.75u", card)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "status.json").write_text(json.dumps(status), encoding="utf-8")
            bot = TelegramCommandBot(token="123:abc", chat_id="1", data_dir=data_dir)
            self.assertIn("影子(7币)", bot.handle_command("/s") or "")
            self.assertIn("⚡ 4笔 3W/1L +1.50u", bot.handle_command("/pnl") or "")
            self.assertIn("⚡ Taker 4笔", bot.handle_command("/sh") or "")


if __name__ == "__main__":
    unittest.main()
