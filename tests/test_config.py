"""Checked-in parameters stay valid and drive the pipeline."""
import unittest

from evaluate_groupkfold import pooled_oof_metrics
from model_utils import build_pipeline
from project_config import load_params, validate_params
import numpy as np


class ParamsTests(unittest.TestCase):
    def test_checked_in_params_are_valid(self):
        params = load_params()
        self.assertAlmostEqual(sum(params["allocation_weights"].values()), 1.0)
        self.assertEqual(params["validation"]["group_column"], "RescuerID")

    def test_invalid_weights_are_rejected(self):
        params = load_params()
        params["allocation_weights"]["funding_gap"] = 0.5
        with self.assertRaises(ValueError):
            validate_params(params)

    def test_pipeline_uses_params(self):
        params = load_params()
        params["model"]["hist_gradient_boosting"]["learning_rate"] = 0.05
        pipeline = build_pipeline("hist_gb", params)
        self.assertEqual(pipeline.named_steps["classifier"].learning_rate, 0.05)

    def test_pooled_oof_metrics(self):
        metrics = pooled_oof_metrics(
            np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])
        )
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["rows"], 4)


if __name__ == "__main__":
    unittest.main()
