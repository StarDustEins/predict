"""Authenticated, sanitized FastAPI trade-report contracts."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from predict.api import create_app
from predict.strategies.preopen_alpha.live.store import LiveOrderStore
from predict.strategies.preopen_alpha.paper import PreOpenPaperRunner
from tests.model_stubs import patch_preopen_model_load
from tests.test_consolidation import _maker_row, _taker_row

TOKEN = "report-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _window(slug: str, epoch: int, *, action: str, version: str) -> dict[str, object]:
    payload = {
        "strategy_variant": version,
        "model_version": 8,
        "model_train_end": "2026-11-27T01:00:00Z",
        "microstructure": {
            "spot": {"bid": 2999.0, "ask": 3001.0},
            "perp": {"bid": 2998.0, "ask": 3000.0},
        },
    }
    return {
        "slug": slug,
        "symbol": "ETH",
        "start_epoch": epoch,
        "end_epoch": epoch + 300,
        "evaluated_at": "2026-11-27T00:00:00Z",
        "secs_before_open": 2.0,
        "fee_rate": 0.01,
        "up_bid": 0.49,
        "up_ask": 0.50,
        "down_bid": 0.50,
        "down_ask": 0.51,
        "p_prior": 0.50,
        "alpha_tilt": 0.1,
        "p_model": 0.60,
        "p_lead": 0.60,
        "cl_live": 3000.5,
        "cl_twap60": 2999.5,
        "cl_lag_secs": 0.1,
        "headstart_source": "chainlink_twap60",
        "action": action,
        "side": "YES",
        "regime": "neutral",
        "ask_price": 0.50,
        "avg_fill_price": 0.50,
        "limit_price": 0.51,
        "shares": 10.0,
        "stake_usdc": 5.0,
        "expected_ev": 0.04,
        "skip_reason": None,
        "payload_json": json.dumps(payload),
    }


def _seed_runner(data_dir: Path) -> PreOpenPaperRunner:
    with patch_preopen_model_load():
        runner = PreOpenPaperRunner(
            symbols=["ETH"],
            preopen_symbols=["ETH"],
            data_dir=data_dir,
            enable_inplay_shadow=True,
            inplay_symbols=["ETH"],
            inplay_profile="universal",
            enable_inplay_maker_shadow=True,
        )
    epoch = int(time.time()) // 300 * 300 - 600
    real_slug = f"eth-updown-5m-{epoch}"
    shadow_slug = f"eth-updown-5m-{epoch + 300}"
    runner.store.record_window(_window(real_slug, epoch, action="TRADE", version="v8.0-Live"))
    runner.store.record_window(
        _window(shadow_slug, epoch + 300, action="SHADOW", version="v8.0-Shadow")
    )
    runner.store.settle_window(shadow_slug, up_won=True, won=1, pnl_usdc=4.9)

    ledger = LiveOrderStore(data_dir / "live.sqlite3")
    ledger.begin_order(
        slug=real_slug,
        symbol="ETH",
        condition_id="private-condition-id",
        token_id="private-token-id",
        side="YES",
        requested_usdc=5.0,
        max_price=0.51,
        fee_rate=0.01,
        start_epoch=epoch,
        end_epoch=epoch + 300,
    )
    ledger.finish_order(
        real_slug,
        status="filled",
        order_id="private-order-id",
        filled_usdc=5.0,
        filled_shares=10.0,
        avg_fill_price=0.50,
        trade_ids=["private-trade-id"],
        tx_hashes=["private-tx-hash"],
        response={"secret": "private-raw-response"},
    )
    ledger.settle_order(real_slug, up_won=True, is_win=True, realized_pnl_usdc=4.9)
    runner.executor = SimpleNamespace(ledger=ledger)

    taker_slug = f"eth-updown-5m-{epoch + 600}"
    taker = dict(_taker_row(taker_slug, "ETH", p_final=0.9))
    taker.update(
        start_epoch=epoch + 600,
        end_epoch=epoch + 900,
        snipe_stake_usdc=5.0,
        snipe_avg_price=0.90,
        payload_json=json.dumps({"profile": "universal", "live_eff_px": 3002.0}),
    )
    runner.store.record_inplay_trade(taker)
    runner.store.settle_inplay_trade(
        taker_slug, up_won=True, snipe_won=1, salvage_delta_pnl=0.0, snipe_pnl=0.5
    )

    maker = dict(_maker_row(shadow_slug, "d5c", "ETH"))
    maker.update(
        start_epoch=epoch + 300,
        end_epoch=epoch + 600,
        limit_price=0.85,
        shares=10.0,
        stake_usdc=5.0,
        p_fair=0.90,
        payload_json=json.dumps({"live_eff_px": 3001.0, "p_min": 0.90}),
    )
    runner.store.record_inplay_maker(maker)
    runner.store.update_inplay_maker_fill(
        shadow_slug, tier="d5c", touched=True, strict_filled=True, min_seen_ask=0.84,
        fill_secs_left=10.0,
    )
    runner.store.settle_inplay_maker(
        shadow_slug, tier="d5c", up_won=True, won=1, pnl_strict_usdc=5.0,
        pnl_touch_usdc=5.0,
    )
    return runner


class ReportApiTests(unittest.TestCase):
    def test_auth_current_ledgers_versions_and_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _seed_runner(Path(tmp))
            try:
                client = TestClient(create_app(runner, token=TOKEN))
                shell = client.get("/report")
                self.assertEqual(shell.status_code, 200)
                self.assertIn("text/html", shell.headers["content-type"])
                self.assertIn("let DATA = null", shell.text)
                self.assertNotIn("private-condition-id", shell.text)
                self.assertNotIn("eth-updown-5m-", shell.text)

                self.assertEqual(client.get("/report/data").status_code, 401)
                self.assertEqual(
                    client.get("/report/data", headers={"Authorization": "Bearer bad"}).status_code,
                    401,
                )
                response = client.get("/report/data?days=30", headers=AUTH)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.headers["cache-control"], "no-store")
                data = response.json()
                self.assertEqual(len(data["orders"]), 1)
                self.assertEqual(len(data["decisions"]), 2)
                self.assertEqual(len(data["shadows"]), 1)
                self.assertEqual(len(data["inplayTakers"]), 1)
                self.assertEqual(len(data["makers"]), 1)
                order = data["orders"][0]
                self.assertEqual(order["version"], "v8.0-Live")
                self.assertEqual(order["model"], 8)
                self.assertEqual(order["pSide"], 0.60)
                self.assertEqual(order["pnl"], 4.9)
                self.assertEqual(data["decisions"][0]["spot"], 3000.0)
                self.assertEqual(data["decisions"][0]["perp"], 2999.0)
                self.assertEqual(data["shadows"][0]["version"], "v8.0-Shadow")
                self.assertEqual(data["inplayTakers"][0]["profile"], "universal")
                self.assertEqual(data["makers"][0]["pnl_strict_usdc"], 5.0)

                serialized = response.text
                for secret in (
                    "private-condition-id",
                    "private-token-id",
                    "private-order-id",
                    "private-trade-id",
                    "private-tx-hash",
                    "private-raw-response",
                ):
                    self.assertNotIn(secret, serialized)
                self.assertEqual(client.get("/report/data?days=0", headers=AUTH).status_code, 422)
            finally:
                runner.executor.ledger.close()
                runner.store.close()

    def test_probe_runner_reads_existing_live_ledger_without_executor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = _seed_runner(Path(tmp))
            runner.executor.ledger.close()
            runner.executor = None
            try:
                client = TestClient(create_app(runner))
                response = client.get("/report/data")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(len(response.json()["orders"]), 1)
                self.assertEqual(response.json()["orders"][0]["pnl"], 4.9)
            finally:
                runner.store.close()

    def test_paper_mode_returns_empty_live_orders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch_preopen_model_load():
                runner = PreOpenPaperRunner(symbols=["ETH"], data_dir=Path(tmp))
            try:
                client = TestClient(create_app(runner))
                response = client.get("/report/data")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["orders"], [])
                self.assertEqual(response.json()["decisions"], [])
            finally:
                runner.store.close()


if __name__ == "__main__":
    unittest.main()
