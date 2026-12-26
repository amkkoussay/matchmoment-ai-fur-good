"""Tests for allocation_study (all synthetic; no real shelter data)."""

import math
import unittest

import numpy as np

import allocation_study as study


class WaterfillOptimalityTests(unittest.TestCase):
    def test_kkt_conditions_hold_on_random_cases(self):
        rng = np.random.default_rng(11)
        for _ in range(200):
            scores = rng.uniform(0.01, 1.0, size=6)
            caps = np.exp(rng.normal(math.log(1500.0), 0.6, size=6))
            budget = float(rng.uniform(0.05, 1.3) * caps.sum())
            x = study.waterfill(scores, caps, budget)
            self.assertLess(study.kkt_residual(scores, caps, budget, x), 1e-6)
            self.assertTrue(np.all(x <= caps + 1e-9))
            self.assertLessEqual(x.sum(), budget + 1e-9)

    def test_beats_brute_force_grid_on_small_case(self):
        scores = np.array([0.8, 0.5, 0.2])
        caps = np.array([300.0, 500.0, 400.0])
        budget = 600.0
        x = study.waterfill(scores, caps, budget)
        objective = float(np.sum(scores * np.log(np.maximum(x, 1e-12))))
        best_grid = -math.inf
        step = 10.0
        for a in np.arange(0, min(caps[0], budget) + step, step):
            for b in np.arange(0, min(caps[1], budget - a) + step, step):
                c = min(caps[2], budget - a - b)
                if min(a, b, c) <= 0:
                    continue
                val = float(np.sum(scores * np.log([a, b, c])))
                best_grid = max(best_grid, val)
        self.assertGreaterEqual(objective, best_grid)

    def test_matches_app_allocator_within_cent_rounding(self):
        # The continuous study allocator must agree with the shipped
        # cent-rounding allocator in app.py on the same inputs.
        import app as app_module

        shelters = [
            {"name": "S1", "priority_score": 0.72, "funding_gap": 900, "match_cap": 900},
            {"name": "S2", "priority_score": 0.45, "funding_gap": 700, "match_cap": 500},
            {"name": "S3", "priority_score": 0.88, "funding_gap": 600, "match_cap": 600},
            {"name": "S4", "priority_score": 0.30, "funding_gap": 1400, "match_cap": 1400},
        ]
        plan, unallocated = app_module.allocate_budget(shelters, 2500.0)
        shipped = {row["name"]: row["allocation"] for row in plan}
        scores = np.array([s["priority_score"] for s in shelters])
        caps = np.array([min(s["funding_gap"], s["match_cap"]) for s in shelters],
                        dtype=float)
        continuous = study.waterfill(scores, caps, 2500.0)
        for shelter, value in zip(shelters, continuous):
            self.assertAlmostEqual(shipped[shelter["name"]], float(value), delta=0.05)
        self.assertAlmostEqual(unallocated, 2500.0 - float(continuous.sum()), delta=0.05)


class WeightStudyTests(unittest.TestCase):
    def test_optimal_allocation_is_an_upper_bound(self):
        for regime in study.REGIMES:
            for s in study.make_scenarios(regime, 5, seed=99):
                x = study.waterfill(s.features @ study.DEFAULT_WEIGHTS,
                                    s.caps, s.budget)
                self.assertLessEqual(study.utility(s.need, s.caps, x),
                                     s.optimal_utility + 1e-9)
                self.assertGreaterEqual(study.regret(study.DEFAULT_WEIGHTS, [s]), 0.0)

    def test_searched_weights_never_worse_than_default_on_train(self):
        train = {r: study.make_scenarios(r, 25, seed=2000 + i)
                 for i, r in enumerate(study.REGIMES)}
        found = study.search_weights(train, step=0.1)
        pooled = [s for sc in train.values() for s in sc]
        self.assertLessEqual(
            study.regret(found["mean_regret_optimal"], pooled),
            study.regret(study.DEFAULT_WEIGHTS, pooled) + 1e-12)
        for w in found.values():
            self.assertAlmostEqual(float(w.sum()), 1.0, places=9)
            self.assertTrue(np.all(w >= 0))

    def test_default_weights_match_params_json(self):
        import json
        from pathlib import Path

        params = json.loads((Path(__file__).resolve().parent.parent
                             / "params.json").read_text(encoding="utf-8"))
        weights = params["allocation_weights"]
        self.assertEqual(weights["supply_runway_urgency"], study.DEFAULT_WEIGHTS[0])
        self.assertEqual(weights["average_adoption_risk"], study.DEFAULT_WEIGHTS[1])
        self.assertEqual(weights["funding_gap"], study.DEFAULT_WEIGHTS[2])
        self.assertEqual(weights["campaign_reach"], study.DEFAULT_WEIGHTS[3])

    def test_simplex_grid_covers_default(self):
        grid = study.simplex_grid(0.05)
        self.assertTrue(any(np.allclose(w, study.DEFAULT_WEIGHTS) for w in grid))
        for w in grid:
            self.assertAlmostEqual(float(w.sum()), 1.0, places=9)


class UncertaintyTests(unittest.TestCase):
    def test_intervals_ordered_and_labelled_synthetic(self):
        result = study.uncertainty_simulation(draws=800, seed=5)
        self.assertEqual(result["label"], "synthetic")
        total_first = 0.0
        for row in result["profiles"]:
            self.assertLessEqual(row["p10"], row["mean"])
            self.assertLessEqual(row["mean"], row["p90"])
            self.assertGreaterEqual(row["prob_capped"], 0.0)
            self.assertLessEqual(row["prob_capped"], 1.0)
            total_first += row["prob_ranked_first"]
        self.assertAlmostEqual(total_first, 1.0, places=3)

    def test_deterministic_under_same_seed(self):
        a = study.uncertainty_simulation(draws=200, seed=42)
        b = study.uncertainty_simulation(draws=200, seed=42)
        self.assertEqual(a, b)

    def test_zero_noise_would_collapse_but_noise_widens(self):
        result = study.uncertainty_simulation(draws=800, seed=5)
        widths = [row["p90"] - row["p10"] for row in result["profiles"]]
        self.assertTrue(all(w > 10 for w in widths))


if __name__ == "__main__":
    unittest.main()
