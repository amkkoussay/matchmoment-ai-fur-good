"""Small smoke tests for the bundled adoption-risk artifact."""
import base64
import hashlib
import io
from pathlib import Path
import unittest

import joblib
import pandas as pd
import sklearn

from model_utils import FEATURES, prepare_features

ROOT = Path(__file__).resolve().parents[1]


class AdoptionModelSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_path = ROOT / "models" / "adoption_model.joblib"
        if model_path.is_file():
            cls.bundle = joblib.load(model_path)
        else:
            raw = base64.b64decode((ROOT / "models" / "adoption_model.joblib.b64").read_bytes())
            assert hashlib.sha256(raw).hexdigest() == "0812c832428da85654eee2f04607678eb5c63d5cfb97189be25ffbf3fb79a48a"
            cls.bundle = joblib.load(io.BytesIO(raw))

    def test_artifact_matches_runtime_version(self):
        self.assertEqual(
            self.bundle["environment"]["scikit_learn"], sklearn.__version__
        )
        self.assertEqual(self.bundle["model_name"], "hist_gb")

    def test_artifact_contains_expected_feature_contract(self):
        self.assertEqual(self.bundle["features"], FEATURES)
        self.assertEqual(len(FEATURES), 19)

    def test_artifact_records_historical_feature_domain(self):
        self.assertIn("Age", self.bundle["feature_ranges"])
        self.assertEqual(self.bundle["feature_ranges"]["Age"], (0, 255))
        self.assertIn("historical external data", self.bundle["data_source"])
        self.assertIn("not the AI Fur Good starter", self.bundle["data_source"])

    def test_model_scores_new_rows(self):
        rows = [
            [1, 18, 307, 0, 1, 1, 0, 0, 2, 1, 2, 2, 2, 1, 1, 0, 41326, 0, 3],
            [2, 48, 0, 0, 2, 2, 0, 0, 2, 1, 1, 1, 1, 1, 1, 50, 41326, 0, 5],
            [1, 6, 265, 307, 1, 1, 2, 0, 1, 2, 2, 2, 2, 1, 2, 0, 41326, 1, 2],
        ]
        frame = pd.DataFrame(rows, columns=FEATURES)
        probabilities = self.bundle["pipeline"].predict_proba(prepare_features(frame))[:, 1]
        self.assertEqual(len(probabilities), 3)
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_missing_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_features(pd.DataFrame([{ "Type": 1 }]))


if __name__ == "__main__":
    unittest.main()
