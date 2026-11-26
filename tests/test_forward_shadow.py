"""Tests for candidate lifecycle capture and forward Shadow analytics."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from predict.strategies.preopen_alpha.paper import LiveBook, PreOpenPaperRunner
from predict.training.forward_shadow import build_forward_candidate_frame


def _candidate(
    *,
    slug: str = "eth-updown-5m-1000",
    stage: str = "final",
    status: str = "fak_no_fill",
) -> dict:
    return {
        "schema_version": 1,
        "recorded_at": "2026-11-26T00:00:00+00:00",
        "scan_id": f"{slug}:{stage}",
        "stage": stage,
        "slug": slug,
        "symbol": "ETH",
        "start_epoch": 1000,
        "end_epoch": 1300,
        "secs_before_open": 3.0,
        "side": "YES",
        "p_prior": 0.5,
        "p_up_raw": 0.6,
        "p_up_model": 0.6,
        "p_side_model": 0.6,
        "ask_price": 0.5,
        "avg_fill_price": 0.5,
        "limit_price": 0.52,
        "shares": 12.0,
        "stake_usdc": 6.0,
        "expected_ev": 0.05,
        "fee_rate": 0.01,
        "min_ev": 0.02,
        "tick_buffer": 0.02,
        "model_version": 7,
        "model_train_end": "2026-11-25T00:00:00+00:00",
        "calibration_version": 1,
        "shadow_reason": None,
        "live_execution": {"executed": False, "status": status},
        "payload": {
            "min_shares": 5.0,
            "max_ask": 0.66,
            "up_asks_top5": [[0.50, 100.0], [0.51, 100.0]],
            "down_asks_top5": [[0.49, 100.0]],
        },
    }


class ForwardShadowTests(unittest.TestCase):
    def test_candidate_outcomes_ev_thresholds_and_execution_controls(self) -> None:
        watch = _candidate(stage="watch")
        watch["scan_id"] = "eth-updown-5m-1000:1"
        final = _candidate()
        low_cash = _candidate(slug="eth-updown-5m-1300", status="insufficient_balance")
        markouts = [
            {
                "slug": final["slug"],
                "horizon_secs": 1,
                "side_mid_markout_px": 0.01,
                "asks_top5": [[0.51, 100.0]],
            },
            {
                "slug": final["slug"],
                "horizon_secs": 5,
                "side_mid_markout_px": 0.02,
            },
        ]
        frame, summary = build_forward_candidate_frame(
            [watch, final, low_cash],
            markouts,
            {final["slug"]: 1, low_cash["slug"]: 0},
        )
        self.assertEqual(len(frame), 3)
        self.assertEqual(summary["final_candidates"], 2)
        self.assertEqual(summary["settled_final_candidates"], 2)
        self.assertEqual(summary["actual_execution"]["fak_no_fill"], 1)
        self.assertEqual(summary["actual_execution"]["insufficient_balance"], 1)
        self.assertEqual(summary["execution_variants"]["tick_002"]["eligible_candidates"], 1)
        self.assertTrue(
            frame.loc[frame["stage"].eq("final"), "nominal_fill_tick_002"].all()
        )
        self.assertEqual(summary["ev_thresholds"]["0.04"]["settled"], 2)
        self.assertIsNotNone(summary["ev_thresholds"]["0.04"]["win_rate_ci95"])
        self.assertIsInstance(frame.iloc[0]["payload"], str)
        final_row = frame[frame["scan_id"].eq(final["scan_id"])].iloc[0]
        self.assertAlmostEqual(final_row["markout_5s_px"], 0.02)
        self.assertGreater(final_row["hypo_pnl_usdc"], 0.0)

    def test_candidate_record_preserves_versions_and_depth_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = PreOpenPaperRunner.__new__(PreOpenPaperRunner)
            runner.candidates_path = Path(tmp) / "candidate_scans.jsonl"
            runner._runtime_updated_at = "2026-11-26T00:00:00+00:00"
            candidate = _candidate(stage="watch")
            decision = SimpleNamespace(
                side=candidate["side"],
                p_model=candidate["p_side_model"],
                ask=candidate["ask_price"],
                fill=SimpleNamespace(
                    avg_price=candidate["avg_fill_price"],
                    limit_price=candidate["limit_price"],
                    shares=candidate["shares"],
                    amount_usdc=candidate["stake_usdc"],
                    expected_ev=candidate["expected_ev"],
                ),
            )
            payload = {
                **candidate["payload"],
                "scan_count": 1,
                "secs_before_open": candidate["secs_before_open"],
                "p_prior": candidate["p_prior"],
                "raw_p_up": candidate["p_up_raw"],
                "calibrated_p_up": candidate["p_up_model"],
                "min_ev": candidate["min_ev"],
                "tick_buffer": candidate["tick_buffer"],
                "model_version": 7,
                "model_train_end": candidate["model_train_end"],
                "calibration_version": 1,
            }
            meta = SimpleNamespace(
                slug=candidate["slug"],
                symbol="ETH",
                start_epoch=1000,
                end_epoch=1300,
                fee_rate=0.01,
            )
            runner._record_candidate_scan(
                meta=meta, decision=decision, payload=payload, stage="watch"
            )
            saved = json.loads(runner.candidates_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["stage"], "watch")
            self.assertEqual(saved["model_train_end"], candidate["model_train_end"])
            self.assertEqual(saved["calibration_version"], 1)
            self.assertEqual(saved["payload"]["up_asks_top5"][0], [0.5, 100.0])

    def test_markout_capture_persists_both_horizons(self) -> None:
        async def scenario() -> None:
            with tempfile.TemporaryDirectory() as tmp:
                runner = PreOpenPaperRunner.__new__(PreOpenPaperRunner)
                runner.markouts_path = Path(tmp) / "markouts.jsonl"
                book = LiveBook(bids={0.51: 20.0}, asks={0.53: 30.0}, updated_ms=1000)
                runner._get_fresh_books = AsyncMock(return_value=(book, book))
                meta = SimpleNamespace(slug="eth-updown-5m-1000", symbol="ETH")
                decision = SimpleNamespace(
                    side="YES",
                    ask=0.50,
                    fill=SimpleNamespace(limit_price=0.52, expected_ev=0.05),
                )
                with (
                    patch(
                        "predict.strategies.preopen_alpha.paper.asyncio.sleep",
                        new=AsyncMock(),
                    ),
                    patch(
                        "predict.strategies.preopen_alpha.paper.time.time",
                        return_value=1.001,
                    ),
                ):
                    await runner._capture_markouts(
                        object(), meta=meta, decision=decision, payload={}
                    )
                rows = [
                    json.loads(line)
                    for line in runner.markouts_path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual([row["horizon_secs"] for row in rows], [1, 5])
                self.assertEqual(rows[0]["status"], "ok")
                self.assertAlmostEqual(rows[0]["mid"], 0.52)
                self.assertAlmostEqual(rows[0]["side_mid_markout_px"], 0.02)
                self.assertEqual(len(rows[0]["asks_top5"]), 1)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
