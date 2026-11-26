"""Regression tests for rolling out-of-sample offline evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from predict.training.evaluate import evaluate_offline_models


class OfflineEvaluationTests(unittest.TestCase):
    def test_rolling_folds_are_causal_and_report_confidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eth_1m.parquet").touch()
            index = pd.date_range("2026-11-01", periods=8 * 24 * 12, freq="5min", tz="UTC")
            frame = pd.DataFrame(
                {
                    "up_twap": (np.arange(len(index)) % 2).astype(float),
                    "p_mm": np.where(np.arange(len(index)) % 2 == 0, 0.49, 0.51),
                },
                index=index,
            )

            def fake_fit(raw: pd.DataFrame, *, train_end: str, **kwargs: object) -> dict:
                cutoff = pd.Timestamp(train_end)
                train = frame[frame.index < cutoff]
                return {
                    "version": 7,
                    "train_end": train_end,
                    "train_last_observed_at": train.index.max().isoformat(),
                    "train_rows": len(train),
                    "default_fee_rate": 0.01,
                }

            def fake_predict(sub: pd.DataFrame, model: dict) -> pd.Series:
                return pd.Series(0.58, index=sub.index)

            with (
                patch("predict.training.evaluate.pd.read_parquet", return_value=frame),
                patch("predict.training.evaluate.training_frame", return_value=frame),
                patch("predict.training.evaluate.fit_model", side_effect=fake_fit) as fit,
                patch("predict.training.evaluate.predict_up_prob", side_effect=fake_predict),
            ):
                result = evaluate_offline_models(
                    ["ETH"], days=4, folds=2, data_dir=root
                )["ETH"]
                self.assertEqual(fit.call_count, 2)
                for fold in result["folds"]:
                    self.assertLess(
                        pd.Timestamp(fold["train_last_observed_at"]),
                        pd.Timestamp(fold["eval_start"]),
                    )
                self.assertEqual(result["evaluation_mode"], "rolling_oos")
                self.assertTrue(result["is_out_of_sample"])
                self.assertEqual(result["n_folds"], 2)
                self.assertEqual(result["model_version"], 7)
                self.assertIsNotNone(result["sim_win_rate_ci95"])

                def leaky_fit(raw: pd.DataFrame, *, train_end: str, **kwargs: object) -> dict:
                    return {
                        "version": 7,
                        "train_end": train_end,
                        "train_last_observed_at": train_end,
                        "train_rows": 2000,
                        "default_fee_rate": 0.01,
                    }

                with patch("predict.training.evaluate.fit_model", side_effect=leaky_fit):
                    with self.assertRaisesRegex(ValueError, "训练数据泄漏"):
                        evaluate_offline_models(["ETH"], days=4, folds=1, data_dir=root)


if __name__ == "__main__":
    unittest.main()
