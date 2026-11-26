"""Unit tests for training data normalization, model archival, and live dataset export."""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from predict.ops.live_archive import (
    _resolve_archive_targets,
    backup_remote_live_data,
    export_live_datasets,
    normalize_window_up_probabilities,
)
from predict.training.market_data import KLINE_COLUMNS, normalize_klines_frame
from predict.training.pipeline import archive_existing_model


class TrainingAndArchiveTests(unittest.TestCase):
    def test_normalize_klines_deduplicates_and_sorts(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "open_time": "2026-11-25T00:02:00Z",
                    "open": 102.0,
                    "high": 103.0,
                    "low": 101.0,
                    "close": 102.5,
                    "volume": 10.0,
                    "close_time": "2026-11-25T00:02:59.999Z",
                    "quote_volume": 1020.0,
                    "trades": 15,
                    "taker_buy_base": 6.0,
                    "taker_buy_quote": 612.0,
                },
                {
                    "open_time": "2026-11-25T00:01:00Z",
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.5,
                    "volume": 8.0,
                    "close_time": "2026-11-25T00:01:59.999Z",
                    "quote_volume": 800.0,
                    "trades": 10,
                    "taker_buy_base": 4.0,
                    "taker_buy_quote": 400.0,
                },
                {
                    "open_time": "2026-11-25T00:02:00Z",
                    "open": 102.0,
                    "high": 104.0,
                    "low": 101.0,
                    "close": 103.0,
                    "volume": 12.0,
                    "close_time": "2026-11-25T00:02:59.999Z",
                    "quote_volume": 1230.0,
                    "trades": 20,
                    "taker_buy_base": 7.0,
                    "taker_buy_quote": 715.0,
                },
            ]
        )
        norm = normalize_klines_frame(raw)
        self.assertEqual(list(norm.columns), KLINE_COLUMNS)
        self.assertEqual(len(norm), 2)
        self.assertEqual(float(norm.iloc[0]["close"]), 100.5)
        self.assertEqual(float(norm.iloc[1]["close"]), 103.0)
        self.assertEqual(str(norm["open_time"].dtype), "datetime64[ns, UTC]")

    def test_archive_existing_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "preopen_alpha_eth_model.json"
            model.write_text('{"version": "7.0"}', encoding="utf-8")
            arch = archive_existing_model(model, archive_dir=root / "archive")
            self.assertIsNotNone(arch)
            assert arch is not None
            self.assertTrue(arch.exists())
            self.assertEqual(arch.read_text(encoding="utf-8"), '{"version": "7.0"}')

    def test_backup_selected_target_preserves_other_latest_data(self) -> None:
        self.assertEqual(_resolve_archive_targets("all"), ["live", "eth", "btc"])
        self.assertEqual(_resolve_archive_targets("eth,btc,eth"), ["eth", "btc"])
        with self.assertRaises(ValueError):
            _resolve_archive_targets("unknown")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            latest_btc = root / "latest" / "btc"
            latest_btc.mkdir(parents=True)
            (latest_btc / "status.json").write_text('{"symbol":"BTC"}', encoding="utf-8")

            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                payload = b'{"symbol":"ETH"}'
                info = tarfile.TarInfo("eth/status.json")
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))

            proc = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=buf.getvalue(), stderr=b""
            )
            with patch("predict.ops.live_archive.subprocess.run", return_value=proc):
                res = backup_remote_live_data(
                    host="test-host",
                    out_dir=root,
                    export_datasets=False,
                    target="eth",
                )

            self.assertEqual(res["synced_targets"], ["eth"])
            self.assertTrue((root / "latest" / "eth" / "status.json").exists())
            self.assertTrue((latest_btc / "status.json").exists())

    def test_window_probability_export_uses_consistent_up_semantics(self) -> None:
        raw = pd.DataFrame(
            {
                "side": ["NO", "YES", None],
                "p_model": [0.70, 0.60, 0.40],
            }
        )
        normalized = normalize_window_up_probabilities(raw)
        self.assertAlmostEqual(normalized.loc[0, "p_model"], 0.30)
        self.assertEqual(normalized.loc[1:, "p_model"].tolist(), [0.60, 0.40])
        self.assertEqual(normalized.loc[0, "p_side_model"], 0.70)
        self.assertEqual(normalized.loc[1, "p_side_model"], 0.60)
        self.assertTrue(pd.isna(normalized.loc[2, "p_side_model"]))
        pd.testing.assert_frame_equal(
            normalize_window_up_probabilities(normalized), normalized
        )

    def test_export_live_datasets_and_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "datasets"
            src.mkdir()

            p_conn = sqlite3.connect(src / "paper.sqlite3")
            p_conn.execute(
                """
                CREATE TABLE paper_windows (
                    slug TEXT, symbol TEXT, start_epoch INTEGER, end_epoch INTEGER,
                    p_prior REAL, p_model REAL, ask_price REAL, expected_ev REAL,
                    action TEXT, up_won INTEGER, payload_json TEXT
                )
                """
            )
            payload = json.dumps(
                {
                    "model_version": "7.0",
                    "p_mm": 0.50,
                    "perp_basis_bps": -1.2,
                    "up_asks_top5": [{"price": 0.48, "size": 120.0}],
                }
            )
            p_conn.execute(
                "INSERT INTO paper_windows VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("eth-5m-1", "ETH", 1000, 1300, 0.50, 0.56, 0.48, 0.05, "TRADE", 1, payload),
            )
            p_conn.commit()
            p_conn.close()

            l_conn = sqlite3.connect(src / "live.sqlite3")
            l_conn.execute(
                """
                CREATE TABLE live_orders (
                    slug TEXT, symbol TEXT, created_at TEXT, status TEXT,
                    filled_usdc REAL, avg_fill_price REAL, won INTEGER, realized_pnl_usdc REAL
                )
                """
            )
            l_conn.execute(
                "INSERT INTO live_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("eth-5m-1", "ETH", "2026-11-25T17:00:00Z", "filled", 10.0, 0.49, 1, 10.4),
            )
            l_conn.commit()
            l_conn.close()

            candidate = {
                "recorded_at": "2026-11-25T17:00:00Z",
                "scan_id": "eth-5m-1:2",
                "stage": "final",
                "slug": "eth-5m-1",
                "symbol": "ETH",
                "side": "YES",
                "p_side_model": 0.56,
                "ask_price": 0.48,
                "avg_fill_price": 0.48,
                "shares": 20.8,
                "stake_usdc": 10.0,
                "expected_ev": 0.05,
                "fee_rate": 0.01,
                "live_execution": {"executed": True, "status": "filled"},
                "payload": {
                    "min_shares": 5.0,
                    "max_ask": 0.66,
                    "up_asks_top5": [[0.48, 120.0]],
                },
            }
            (src / "candidate_scans.jsonl").write_text(
                json.dumps(candidate) + "\n", encoding="utf-8"
            )
            markout = {
                "slug": "eth-5m-1",
                "horizon_secs": 1,
                "side_mid_markout_px": 0.01,
                "asks_top5": [[0.49, 100.0]],
            }
            (src / "markouts.jsonl").write_text(
                json.dumps(markout) + "\n", encoding="utf-8"
            )

            res = export_live_datasets(source_dir=src, datasets_dir=dst)
            self.assertEqual(res["windows_rows"], 1)
            self.assertEqual(res["orders_rows"], 1)
            self.assertEqual(res["candidate_rows"], 1)
            self.assertEqual(res["markout_rows"], 1)
            self.assertTrue((dst / "live_candidate_scans.parquet").exists())
            self.assertTrue((dst / "live_markouts.parquet").exists())
            self.assertEqual(
                res["forward_shadow"]["ev_thresholds"]["0.04"]["settled"], 1
            )
            self.assertTrue((dst / "live_windows.parquet").exists())
            self.assertTrue((dst / "live_orders.parquet").exists())
            cal = res["calibration"]
            self.assertEqual(cal["live_wins"], 1)
            self.assertAlmostEqual(cal["avg_fill_slippage_px"], 0.01, places=4)

    def test_shadow_archive_skips_split_low_balance_backfill_and_unifies_polarity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            dst = Path(tmp) / "datasets"
            for sub in ("legacy", "eth", "btc"):
                (src / sub).mkdir(parents=True)

            schema = """
                CREATE TABLE paper_windows (
                    slug TEXT, symbol TEXT, start_epoch INTEGER, end_epoch INTEGER,
                    secs_before_open REAL, fee_rate REAL, up_ask REAL, down_ask REAL,
                    p_prior REAL, p_model REAL,
                    ask_price REAL, avg_fill_price REAL, shares REAL, stake_usdc REAL,
                    expected_ev REAL, action TEXT, side TEXT, skip_reason TEXT,
                    up_won INTEGER, pnl_usdc REAL, payload_json TEXT
                )
            """
            # 1) Native ETH SHADOW on NO: p_model in SQLite is side win prob (0.62 -> p_up=0.38)
            conn_eth = sqlite3.connect(src / "eth" / "paper.sqlite3")
            conn_eth.execute(schema)
            conn_eth.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "eth-updown-5m-2000",
                    "ETH",
                    2000,
                    2300,
                    3.0,
                    0.01,
                    0.52,
                    0.48,
                    0.50,
                    0.62,
                    0.48,
                    0.48,
                    12.5,
                    6.0,
                    0.04,
                    "SHADOW",
                    "NO",
                    "余额不足(余额=1.90u)",
                    0,
                    6.35,
                    json.dumps(
                        {
                            "strategy_variant": "v7.2-Split",
                            "raw_p_up": 0.38,
                            "calibrated_p_up": 0.38,
                        }
                    ),
                ),
            )
            conn_eth.commit()
            conn_eth.close()

            # 2) Split BTC SKIP row: even with rich book + strong tilt, must NOT be backfilled
            conn_btc = sqlite3.connect(src / "btc" / "paper.sqlite3")
            conn_btc.execute(schema)
            conn_btc.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "btc-updown-5m-2000",
                    "BTC",
                    2000,
                    2300,
                    2.5,
                    0.01,
                    0.52,
                    0.48,
                    0.50,
                    0.35,
                    0.50,
                    None,
                    None,
                    None,
                    None,
                    "SKIP",
                    None,
                    "盘口深度不足或滑点后净利不合格",
                    0,
                    0.0,
                    json.dumps(
                        {
                            "strategy_variant": "v7.2-Split",
                            "min_ev": 0.03,
                            "max_ask": 0.65,
                            "tick_buffer": 0.01,
                            "base_stake_usdc": 6.0,
                            "down_asks_top5": [[0.48, 200.0]],
                            "up_asks_top5": [[0.52, 200.0]],
                        }
                    ),
                ),
            )
            conn_btc.commit()
            conn_btc.close()

            # 3) Legacy low-balance SKIP on NO (p_model=0.36 Up -> p_side=0.64 NO)
            conn_leg = sqlite3.connect(src / "legacy" / "paper.sqlite3")
            conn_leg.execute(schema)
            conn_leg.execute(
                "INSERT INTO paper_windows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    "eth-updown-5m-1700",
                    "ETH",
                    1700,
                    2000,
                    4.0,
                    0.01,
                    0.52,
                    0.48,
                    0.50,
                    0.36,
                    0.52,
                    None,
                    None,
                    None,
                    None,
                    "SKIP",
                    None,
                    "盘口深度不足或滑点后净利不合格",
                    0,
                    0.0,
                    json.dumps(
                        {
                            "strategy_variant": "v7.0",
                            "min_ev": 0.02,
                            "max_ask": 0.66,
                            "tick_buffer": 0.01,
                            "base_stake_usdc": 6.0,
                            "down_asks_top5": [[0.48, 200.0]],
                            "up_asks_top5": [[0.52, 200.0]],
                        }
                    ),
                ),
            )
            conn_leg.commit()
            conn_leg.close()

            res = export_live_datasets(source_dir=src, datasets_dir=dst)
            self.assertEqual(res["shadow_rows"], 2)
            sh = pd.read_parquet(dst / "live_shadow_signals.parquet")
            self.assertEqual(set(sh["slug"].tolist()), {"eth-updown-5m-2000", "eth-updown-5m-1700"})
            for _, r in sh.iterrows():
                self.assertEqual(r["side"], "NO")
                self.assertGreater(float(r["p_model"]), 0.50)
                self.assertAlmostEqual(float(r["p_model"]), float(r["p_side_model"]), places=6)
                self.assertAlmostEqual(
                    float(r["p_up_model"]), 1.0 - float(r["p_side_model"]), places=6
                )


if __name__ == "__main__":
    unittest.main()
