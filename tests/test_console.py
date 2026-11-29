"""The built shadcn console is served without exposing authenticated API data."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from predict.api import create_app


class ConsoleStaticTests(unittest.TestCase):
    def test_spa_shell_and_asset_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text("<html><body>console shell</body></html>")
            (root / "app.js").write_text("console.log('ok')")
            client = TestClient(create_app(object(), console_dir=root))

            shell = client.get("/console/")
            self.assertEqual(shell.status_code, 200)
            self.assertIn("console shell", shell.text)
            self.assertEqual(shell.headers["cache-control"], "no-store")
            self.assertEqual(client.get("/console/app.js").text, "console.log('ok')")

            navigation = client.get("/console/orders", headers={"Accept": "text/html"})
            self.assertEqual(navigation.status_code, 200)
            self.assertIn("console shell", navigation.text)
            self.assertEqual(client.get("/console/missing.js").status_code, 404)
            self.assertEqual(client.get("/console/orders").status_code, 404)
            self.assertEqual(client.get("/health").status_code, 200)

    def test_missing_build_leaves_api_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = TestClient(create_app(object(), console_dir=Path(tmp)))
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/console/").status_code, 404)


if __name__ == "__main__":
    unittest.main()
