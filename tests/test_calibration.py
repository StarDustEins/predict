"""Tests for OOF probability calibration and model/calibration version matching."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from predict.strategies.preopen_alpha.model import (
    FEATURES,
    MODEL_VERSION,
    TREE_FEATURES,
    calibrated_alpha_tilt,
    load_model,
)
from predict.training.evaluate import fit_probability_calibrator


class ProbabilityCalibrationTests(unittest.TestCase):
    def test_oof_platt_shrinks_overconfidence_and_drives_alpha(self) -> None:
        rng = np.random.default_rng(7)
        raw_logit = rng.normal(0.0, 1.2, size=5000)
        raw_p = 1.0 / (1.0 + np.exp(-raw_logit))
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(0.45 * raw_logit + 0.1))))
        cal = fit_probability_calibrator(raw_p, y)
        self.assertTrue(cal["enabled"])
        self.assertLess(cal["a"], 0.8)
        self.assertLess(cal["oof_logloss_calibrated"], cal["oof_logloss_raw"])

        effective, raw_up, calibrated_up = calibrated_alpha_tilt(
            0.50, 1.0, {"probability_calibrator": cal}
        )
        self.assertGreater(raw_up, 0.70)
        self.assertLess(calibrated_up, raw_up)
        self.assertAlmostEqual(
            effective,
            np.log(calibrated_up / (1.0 - calibrated_up)),
            places=6,
        )

        small = fit_probability_calibrator(raw_p[:100], y[:100])
        self.assertFalse(small["enabled"])
        _, _, unchanged = calibrated_alpha_tilt(
            0.50, 1.0, {"probability_calibrator": small}
        )
        self.assertAlmostEqual(unchanged, 1.0 / (1.0 + np.exp(-1.0)), places=6)

    def test_load_model_only_attaches_matching_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "preopen_alpha_eth_model.json"
            model = {
                "version": MODEL_VERSION,
                "symbol": "ETH",
                "train_end": "2026-11-26T00:00:00+00:00",
                "features": list(FEATURES),
                "lgbm_fusion": {
                    "tree_features": list(TREE_FEATURES),
                    "ind_models": ["placeholder"],
                    "res_models": ["placeholder"],
                },
            }
            path.write_text(json.dumps(model), encoding="utf-8")
            cal_path = path.with_name(f"{path.stem}_calibration.json")
            cal = {
                "symbol": "ETH",
                "model_train_end": model["train_end"],
                "version": 1,
                "method": "platt_identity_regularized",
                "enabled": True,
                "a": 0.8,
                "b": 0.0,
            }
            cal_path.write_text(json.dumps(cal), encoding="utf-8")
            with patch("predict.strategies.preopen_alpha.model.fit._get_fusion_boosters"):
                loaded = load_model("ETH", path=path)
                self.assertEqual(loaded["probability_calibrator"]["a"], 0.8)

                cal["model_train_end"] = "2026-11-25T00:00:00+00:00"
                cal_path.write_text(json.dumps(cal), encoding="utf-8")
                loaded = load_model("ETH", path=path)
                self.assertNotIn("probability_calibrator", loaded)


if __name__ == "__main__":
    unittest.main()
