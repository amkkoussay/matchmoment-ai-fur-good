"""Flask integration tests for the public MatchMoment demo boundary."""
from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

import app as matchmoment

ROOT = Path(__file__).resolve().parents[1]


class PublicDemoApiTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        matchmoment.DB_PATH = Path(self.temp_dir.name) / "test.db"
        matchmoment.ADMIN_TOKEN = ""
        matchmoment.init_db()
        self.client = matchmoment.app.test_client()
        session = self.client.get("/api/demo/session")
        self.assertEqual(session.status_code, 200)
        self.csrf = session.get_json()["csrf_token"]
        self.headers = {"X-CSRF-Token": self.csrf}

    def tearDown(self):
        self.temp_dir.cleanup()

    def post_json(self, route, payload):
        return self.client.post(route, json=payload, headers=self.headers)

    def test_dashboard_uses_illustrative_seed_data(self):
        response = self.client.get("/api/dashboard")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["summary"]["demo_mode"])
        self.assertEqual(data["summary"]["shelter_count"], 6)
        self.assertEqual(data["summary"]["animal_count"], 25)

    def test_mutations_require_csrf(self):
        response = self.client.post(
            "/api/allocate", json={"budget": 1000}
        )
        self.assertEqual(response.status_code, 403)

    def test_allocation_preview_respects_budget_and_shelter_caps(self):
        response = self.post_json("/api/allocate", {"budget": 12000})
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertLessEqual(result["allocated"], result["budget"])
        self.assertAlmostEqual(
            result["allocated"] + result["unallocated"], result["budget"], places=2
        )
        for item in result["items"]:
            self.assertLessEqual(item["allocation"], item["allocation_cap"] + 1e-9)

    def test_engagement_is_session_bound_deduplicated_and_simulated(self):
        request_id = uuid4().hex
        payload = {"animal_id": "PH-001", "action": "support", "request_id": request_id}
        first = self.post_json("/api/engagements", payload)
        self.assertEqual(first.status_code, 200, first.get_json())
        self.assertFalse(first.get_json()["duplicate"])
        self.assertIn("simulated", first.get_json()["message"])

        retry = self.post_json("/api/engagements", payload)
        self.assertEqual(retry.status_code, 200)
        self.assertTrue(retry.get_json()["duplicate"])

        second_id = uuid4().hex
        duplicate_action = self.post_json(
            "/api/engagements",
            {"animal_id": "PH-001", "action": "support", "request_id": second_id},
        )
        self.assertEqual(duplicate_action.status_code, 409)

    def test_admin_mutations_are_disabled_without_admin_secret(self):
        tests = [
            ("/api/sponsor/settings", {"campaign_budget": 10, "dollars_per_point": 0.1}),
            ("/api/shelters/1", {"food_days": 1, "medical_days": 1, "daily_cost": 1,
                                  "funding_gap": 1, "campaign_reach": 1, "match_cap": 1}),
            ("/api/reset-demo", {}),
        ]
        for route, payload in tests:
            with self.subTest(route=route):
                response = self.post_json(route, payload)
                self.assertEqual(response.status_code, 403)
                self.assertIn("disabled", response.get_json()["error"].lower())

    def test_fresh_csv_is_scored_and_saved_against_known_shelter(self):
        source = (ROOT / "static" / "raw_animal_template.csv").read_bytes()
        response = self.client.post(
            "/api/animals/score",
            data={"file": (io.BytesIO(source), "sample.csv")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200, response.get_json())
        result = response.get_json()
        self.assertEqual(result["imported"], 3)
        self.assertEqual(len(result["records"]), 3)
        for record in result["records"]:
            self.assertGreaterEqual(record["risk_100d"], 0)
            self.assertLessEqual(record["risk_100d"], 1)
            self.assertEqual(record["source"], "real_model")

    def test_unknown_shelter_is_rejected_without_creating_fake_profile(self):
        csv_text = (ROOT / "static" / "raw_animal_template.csv").read_text(encoding="utf-8")
        csv_text = csv_text.replace("Paws Haven", "Imaginary Rescue")
        response = self.client.post(
            "/api/animals/score",
            data={"file": (io.BytesIO(csv_text.encode()), "unknown.csv")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Unknown shelter", response.get_json()["error"])
        dashboard = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dashboard["summary"]["shelter_count"], 6)

    def test_features_outside_training_domain_are_rejected(self):
        csv_text = (ROOT / "static" / "raw_animal_template.csv").read_text(encoding="utf-8")
        csv_text = csv_text.replace(",18,307,", ",-18,307,", 1)
        response = self.client.post(
            "/api/animals/score",
            data={"file": (io.BytesIO(csv_text.encode()), "negative.csv")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("historical training range", response.get_json()["error"].lower())

    def test_non_numeric_feature_is_rejected_instead_of_silently_imputed(self):
        csv_text = (ROOT / "static" / "raw_animal_template.csv").read_text(encoding="utf-8")
        csv_text = csv_text.replace(",18,307,", ",eighteen,307,", 1)
        response = self.client.post(
            "/api/animals/score",
            data={"file": (io.BytesIO(csv_text.encode()), "nonnumeric.csv")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("must be numeric", response.get_json()["error"].lower())

    def test_demo_animal_ids_cannot_be_overwritten(self):
        csv_text = (ROOT / "static" / "raw_animal_template.csv").read_text(encoding="utf-8")
        csv_text = csv_text.replace("MM-TEST-001", "PH-001")
        response = self.client.post(
            "/api/animals/score",
            data={"file": (io.BytesIO(csv_text.encode()), "reserved.csv")},
            headers=self.headers,
            content_type="multipart/form-data",
        )
        # The conflict is detected during the database write and rolls back the full batch.
        self.assertEqual(response.status_code, 400)
        self.assertIn("reserved", response.get_json()["error"].lower())
        dashboard = self.client.get("/api/dashboard").get_json()
        self.assertEqual(dashboard["summary"]["animal_count"], 25)

    def test_security_headers_are_present(self):
        response = self.client.get("/")
        self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(response.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin")


if __name__ == "__main__":
    unittest.main()
