import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from predict.reactive_console.server import create_app


def _payload() -> dict:
    return {
        "strategies": [{
            "name": "btc-15m", "symbol": "BTC", "horizon_min": 15,
            "enabled": True, "live": False, "taker": True, "maker": False,
            "stake_usd": 10, "kind": "v38", "custom_rule": {"scale": 0.5},
        }],
        "notifications": {"enabled": True, "digest_minutes": 30, "no_order": True},
    }


class ReactiveServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.config = root / "strategies.json"
        self.config.write_text(json.dumps(_payload()), encoding="utf-8")
        static = root / "static"
        static.mkdir()
        (static / "index.html").write_text("<main>Reactive console</main>", encoding="utf-8")
        self.client = TestClient(create_app(
            config_path=self.config,
            paper_path=root / "paper.sqlite3",
            live_path=root / "live.sqlite3",
            static_dir=static,
        ))

    def tearDown(self) -> None:
        self.client.close()
        self.tmp.cleanup()

    def test_overview_static_host_and_missing_market(self) -> None:
        response = self.client.get("/api/overview?mode=paper&days=30")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["stats"]["records"], 0)
        self.assertEqual(data["strategies"][0]["name"], "btc-15m")
        self.assertNotIn("custom_rule", data["strategies"][0])
        self.assertEqual(data["notifications"]["digest_minutes"], 30)
        self.assertEqual(self.client.get("/").text, "<main>Reactive console</main>")
        market = self.client.get("/api/market?strategy=btc-15m")
        self.assertEqual(market.status_code, 200)
        self.assertEqual(market.json()["windows"], [])
        missing_window = self.client.get("/api/market?strategy=btc-15m&slug=nope")
        self.assertEqual(missing_window.status_code, 404)
        log = self.client.get("/api/strategy-log?strategy=btc-15m")
        self.assertEqual(log.status_code, 200)
        self.assertEqual(log.json()["events"], [])
        missing_log = self.client.get("/api/strategy-log?strategy=nope")
        self.assertEqual(missing_log.status_code, 404)

    def test_strategy_update_preserves_advanced_fields(self) -> None:
        fingerprint = self.client.get("/api/overview").json()["fingerprint"]
        response = self.client.put("/api/strategies/btc-15m", json={
            "fingerprint": fingerprint, "enabled": False, "live": False,
            "taker": False, "maker": True, "stake_usd": 25,
        })
        self.assertEqual(response.status_code, 200, response.text)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["strategies"][0]["stake_usd"], 25)
        self.assertEqual(saved["strategies"][0]["custom_rule"], {"scale": 0.5})
        stale = self.client.put("/api/strategies/btc-15m", json={
            "fingerprint": fingerprint, "enabled": True, "live": False,
            "taker": True, "maker": False, "stake_usd": 30,
        })
        self.assertEqual(stale.status_code, 409)

    def test_notification_update(self) -> None:
        fingerprint = self.client.get("/api/overview").json()["fingerprint"]
        response = self.client.put("/api/notifications", json={
            "fingerprint": fingerprint, "enabled": False,
            "digest_minutes": 60, "no_order": False,
        })
        self.assertEqual(response.status_code, 200, response.text)
        saved = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(saved["notifications"]["digest_minutes"], 60)
        self.assertFalse(saved["notifications"]["enabled"])


if __name__ == "__main__":
    unittest.main()
