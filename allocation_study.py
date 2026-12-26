"""Allocation-weight study for MatchMoment's transparent prioritization rule.

Everything in this module is SYNTHETIC and labelled as such. It does not use
real shelter data, does not predict donations, and makes no claim about real
funding outcomes. It answers two narrower, checkable questions:

1. Given priority scores, is the capped proportional (water-filling)
   allocator in ``app.allocate_budget`` actually optimal for a stated
   objective? Yes: it is the exact solution of
   ``maximize sum_i s_i * log(x_i)`` subject to ``sum(x) <= budget`` and
   ``0 <= x_i <= cap_i``. ``kkt_residual`` verifies the KKT conditions
   numerically, and the tests check it against brute-force grid search.

2. Are the product weights 40/35/15/10 (supply urgency / adoption risk /
   funding gap / campaign reach, from ``params.json``) a defensible choice,
   or would other weights do materially better? There is no labelled real
   outcome data to learn weights from (``real-data/train.csv`` is not
   distributed with this repo), so this study tests robustness across a
   *family* of plausible synthetic "true need" regimes instead of pretending
   one ground truth exists. For each regime we know the exact optimal
   allocation (marginal-utility equalization under saturating utility), so
   regret of any weight vector is measured against a real optimum, on
   held-out scenarios the weight search never saw.

3. Uncertainty: Monte Carlo perturbation of the input scores shows the
   allocation as a range (p10/p90, probability of being capped, probability
   of ranking first) instead of one falsely precise number.

Run ``python allocation_study.py`` to reproduce every number quoted in
``docs/allocation-optimization.md``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

FEATURES = ("supply", "risk", "gap", "reach")
DEFAULT_WEIGHTS = np.array([0.40, 0.35, 0.15, 0.10])  # params.json, 40/35/15/10
SCORE_FLOOR = 0.01  # same floor app.allocate_budget applies to priority_score
SATURATION_SCALE = 0.5  # utility scale = SATURATION_SCALE * cap (assumption)


# ---------------------------------------------------------------------------
# Allocator: capped proportional water-filling (continuous version of
# app.allocate_budget, which additionally rounds to whole cents).
# ---------------------------------------------------------------------------

def waterfill(scores: np.ndarray, caps: np.ndarray, budget: float) -> np.ndarray:
    """Allocate ``budget`` proportionally to ``scores`` under per-shelter caps.

    Exact maximizer of ``sum(s_i * log(x_i))`` s.t. ``sum(x) <= budget``,
    ``0 <= x_i <= cap_i`` (see module docstring; verified by kkt_residual).
    """
    scores = np.maximum(np.asarray(scores, dtype=float), SCORE_FLOOR)
    caps = np.asarray(caps, dtype=float)
    x = np.zeros_like(caps)
    active = caps > 0
    remaining = float(budget)
    while remaining > 1e-12 and active.any():
        share = remaining * scores[active] / scores[active].sum()
        room = caps[active] - x[active]
        capped = share >= room
        idx = np.flatnonzero(active)
        if capped.any():
            fill = idx[capped]
            x[fill] = caps[fill]
            remaining -= float(room[capped].sum())
            active[fill] = False
        else:
            x[idx] += share
            remaining = 0.0
    return x


def kkt_residual(scores: np.ndarray, caps: np.ndarray, budget: float,
                 x: np.ndarray) -> float:
    """Largest KKT violation for max sum(s_i log x_i), sum(x)<=budget, x<=cap.

    KKT: there is a lambda >= 0 with s_i/x_i == lambda for uncapped funded
    shelters, s_i/x_i >= lambda for capped shelters, and lambda == 0 if the
    budget is not exhausted. Returns 0.0 (up to float error) at the optimum.
    """
    scores = np.maximum(np.asarray(scores, dtype=float), SCORE_FLOOR)
    caps = np.asarray(caps, dtype=float)
    x = np.asarray(x, dtype=float)
    funded_uncapped = (x > 1e-9) & (x < caps - 1e-9)
    capped = (x >= caps - 1e-9) & (caps > 0)
    if funded_uncapped.any():
        lam = float(np.median(scores[funded_uncapped] / x[funded_uncapped]))
    elif capped.any():
        lam = float(np.min(scores[capped] / x[capped]))
    else:
        lam = 0.0
    violations = [0.0, float(np.max(x - caps)) if len(x) else 0.0,
                  float(x.sum() - budget)]
    if funded_uncapped.any():
        violations.append(float(np.max(np.abs(
            scores[funded_uncapped] / x[funded_uncapped] - lam))))
    if capped.any():
        violations.append(float(np.max(np.maximum(
            0.0, lam - scores[capped] / x[capped]))))
    if x.sum() < budget - 1e-9 and funded_uncapped.any():
        violations.append(lam)  # slack budget forces lambda == 0
    return max(violations)


def optimal_allocation(need: np.ndarray, caps: np.ndarray, budget: float) -> np.ndarray:
    """Exact optimum of saturating utility sum(n_i*(1-exp(-x_i/(k*cap_i)))).

    Solved by bisection on the marginal-utility multiplier lambda:
    x_i(lambda) = clip(k*cap_i*log(n_i/(lambda*k*cap_i)), 0, cap_i).
    This is the reference every weight vector's regret is measured against.
    """
    need = np.asarray(need, dtype=float)
    caps = np.asarray(caps, dtype=float)
    scale = SATURATION_SCALE * np.maximum(caps, 1e-9)
    if budget >= caps.sum():
        return caps.copy()

    def total(lam: float) -> float:
        x = scale * np.log(np.maximum(need, 1e-12) / (lam * scale))
        return float(np.clip(x, 0.0, caps).sum())

    lo, hi = 1e-12, 1e12
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if total(mid) > budget:
            lo = mid
        else:
            hi = mid
    lam = math.sqrt(lo * hi)
    x = scale * np.log(np.maximum(need, 1e-12) / (lam * scale))
    return np.clip(x, 0.0, caps)


def utility(need: np.ndarray, caps: np.ndarray, x: np.ndarray) -> float:
    scale = SATURATION_SCALE * np.maximum(caps, 1e-9)
    return float(np.sum(need * (1.0 - np.exp(-x / scale))))


# ---------------------------------------------------------------------------
# Synthetic scenarios. Features mirror app.shelter_rows' four [0,1] scores.
# "True need" regimes are assumptions, stated here, not measurements.
# ---------------------------------------------------------------------------

def true_need(regime: str, f: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    supply, risk, gap, reach = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    if regime == "balanced_linear":      # matches the default weights exactly
        need = 0.40 * supply + 0.35 * risk + 0.15 * gap + 0.10 * reach
    elif regime == "supply_critical":
        need = 0.65 * supply**2 + 0.20 * risk + 0.10 * gap + 0.05 * reach
    elif regime == "risk_critical":
        need = 0.15 * supply + 0.65 * risk**1.5 + 0.10 * gap + 0.10 * reach
    elif regime == "supply_risk_interaction":
        need = 0.25 * supply + 0.25 * risk + 0.45 * supply * risk + 0.05 * reach
    elif regime == "gap_dominant":
        need = 0.20 * supply + 0.20 * risk + 0.50 * gap + 0.10 * reach
    elif regime == "reach_matters":
        need = 0.25 * supply + 0.25 * risk + 0.10 * gap + 0.40 * reach**1.5
    else:
        raise ValueError(f"unknown regime: {regime}")
    # Idiosyncratic need no feature observes: puts a floor under regret so
    # no weight vector can look perfect.
    return need * np.exp(rng.normal(0.0, 0.15, size=len(f)))


REGIMES = ("balanced_linear", "supply_critical", "risk_critical",
           "supply_risk_interaction", "gap_dominant", "reach_matters")


@dataclass
class Scenario:
    regime: str
    features: np.ndarray  # (n_shelters, 4) in [0,1]
    caps: np.ndarray
    budget: float
    need: np.ndarray
    optimal_utility: float


def make_scenarios(regime: str, count: int, seed: int,
                   n_shelters: int = 8) -> list[Scenario]:
    rng = np.random.default_rng(seed)
    scenarios = []
    for _ in range(count):
        # Correlated-ish features: a shared shelter "strain" factor plus noise.
        strain = rng.normal(0.0, 0.18, size=(n_shelters, 1))
        features = np.clip(0.5 + strain + rng.normal(0.0, 0.22, size=(n_shelters, 4)),
                           0.02, 0.98)
        caps = np.exp(rng.normal(math.log(1800.0), 0.55, size=n_shelters))
        budget = float(rng.uniform(0.3, 0.7) * caps.sum())
        need = true_need(regime, features, rng)
        opt = utility(need, caps, optimal_allocation(need, caps, budget))
        scenarios.append(Scenario(regime, features, caps, budget, need, opt))
    return scenarios


def regret(weights: np.ndarray, scenarios: list[Scenario]) -> float:
    """Mean relative utility loss vs the exact optimum, over scenarios."""
    losses = []
    for s in scenarios:
        scores = np.maximum(s.features @ weights, SCORE_FLOOR)
        x = waterfill(scores, s.caps, s.budget)
        losses.append((s.optimal_utility - utility(s.need, s.caps, x))
                      / s.optimal_utility)
    return float(np.mean(losses))


def simplex_grid(step: float = 0.05) -> list[np.ndarray]:
    """All weight vectors on the 4-simplex at the given step (sums to 1)."""
    units = round(1.0 / step)
    out = []
    for a in range(units + 1):
        for b in range(units + 1 - a):
            for c in range(units + 1 - a - b):
                d = units - a - b - c
                out.append(np.array([a, b, c, d], dtype=float) * step)
    return out


def search_weights(train_by_regime: dict[str, list[Scenario]],
                   step: float = 0.05) -> dict[str, np.ndarray]:
    """Grid-search weights minimizing mean regret, and minimax regime regret."""
    candidates = simplex_grid(step)
    if not any(np.allclose(c, DEFAULT_WEIGHTS) for c in candidates):
        candidates.append(DEFAULT_WEIGHTS.copy())
    best_mean, best_minimax = None, None
    for w in candidates:
        per_regime = [regret(w, sc) for sc in train_by_regime.values()]
        mean_r, max_r = float(np.mean(per_regime)), float(np.max(per_regime))
        if best_mean is None or mean_r < best_mean[0]:
            best_mean = (mean_r, w)
        if best_minimax is None or max_r < best_minimax[0]:
            best_minimax = (max_r, w)
    return {"mean_regret_optimal": best_mean[1],
            "minimax_regret_optimal": best_minimax[1]}


# ---------------------------------------------------------------------------
# Uncertainty simulation: input-score noise -> allocation ranges.
# ---------------------------------------------------------------------------

# Synthetic six-profile example at demo scale (NOT the app's seed rows and
# not real shelters): features are [supply, risk, gap, reach], caps in
# currency units, budget 2500 like params.json's demo default.
UNCERTAINTY_EXAMPLE = {
    "names": ["Profile A", "Profile B", "Profile C",
              "Profile D", "Profile E", "Profile F"],
    "features": np.array([
        [0.72, 0.61, 0.54, 0.38],
        [0.45, 0.78, 0.31, 0.66],
        [0.88, 0.42, 0.67, 0.22],
        [0.30, 0.55, 0.48, 0.81],
        [0.63, 0.69, 0.25, 0.45],
        [0.52, 0.36, 0.59, 0.57],
    ]),
    "caps": np.array([900.0, 700.0, 600.0, 1400.0, 800.0, 500.0]),
    "budget": 2500.0,
    # Assumed measurement noise (sd) per feature: risk is a model score, so
    # it gets the widest noise; these are assumptions, not measured errors.
    "noise_sd": np.array([0.06, 0.08, 0.05, 0.05]),
}


def uncertainty_simulation(draws: int = 4000, seed: int = 20261226,
                           weights: np.ndarray = DEFAULT_WEIGHTS) -> dict:
    ex = UNCERTAINTY_EXAMPLE
    rng = np.random.default_rng(seed)
    base_scores = np.maximum(ex["features"] @ weights, SCORE_FLOOR)
    base = waterfill(base_scores, ex["caps"], ex["budget"])
    allocations = np.empty((draws, len(ex["names"])))
    for i in range(draws):
        noisy = np.clip(ex["features"] + rng.normal(0.0, ex["noise_sd"],
                                                    size=ex["features"].shape),
                        0.0, 1.0)
        scores = np.maximum(noisy @ weights, SCORE_FLOOR)
        allocations[i] = waterfill(scores, ex["caps"], ex["budget"])
    rows = []
    for j, name in enumerate(ex["names"]):
        col = allocations[:, j]
        rows.append({
            "profile": name,
            "point_allocation": round(float(base[j]), 2),
            "mean": round(float(col.mean()), 2),
            "p10": round(float(np.percentile(col, 10)), 2),
            "p90": round(float(np.percentile(col, 90)), 2),
            "prob_capped": round(float(np.mean(col >= ex["caps"][j] - 1e-9)), 4),
            "prob_ranked_first": round(
                float(np.mean(np.argmax(allocations, axis=1) == j)), 4),
        })
    return {"label": "synthetic", "draws": draws, "seed": seed,
            "budget": ex["budget"], "profiles": rows}


def run_study(train_per_regime: int = 120, test_per_regime: int = 200,
              grid_step: float = 0.05) -> dict:
    train = {r: make_scenarios(r, train_per_regime, seed=1000 + i)
             for i, r in enumerate(REGIMES)}
    test = {r: make_scenarios(r, test_per_regime, seed=5000 + i)
            for i, r in enumerate(REGIMES)}
    found = search_weights(train, step=grid_step)
    contenders = {
        "default_40_35_15_10": DEFAULT_WEIGHTS,
        "equal_25_each": np.array([0.25, 0.25, 0.25, 0.25]),
        "supply_only": np.array([1.0, 0.0, 0.0, 0.0]),
        "risk_only": np.array([0.0, 1.0, 0.0, 0.0]),
        "mean_regret_optimal": found["mean_regret_optimal"],
        "minimax_regret_optimal": found["minimax_regret_optimal"],
    }
    results = {}
    for name, w in contenders.items():
        per_regime = {r: round(regret(w, test[r]), 4) for r in REGIMES}
        results[name] = {
            "weights": [round(float(v), 3) for v in w],
            "held_out_mean_regret": round(float(np.mean(list(per_regime.values()))), 4),
            "held_out_worst_regime_regret": round(float(np.max(list(per_regime.values()))), 4),
            "per_regime_regret": per_regime,
        }
    # Sensitivity: shift each default weight by +/-0.10, renormalize rest.
    sensitivity = {}
    pooled_test = [s for sc in test.values() for s in sc]
    base_regret = regret(DEFAULT_WEIGHTS, pooled_test)
    for i, feature in enumerate(FEATURES):
        for delta in (+0.10, -0.10):
            w = DEFAULT_WEIGHTS.copy()
            w[i] = max(0.0, w[i] + delta)
            w = w / w.sum()
            sensitivity[f"{feature}{delta:+.2f}"] = round(
                regret(w, pooled_test) - base_regret, 4)
    # KKT check on random allocator inputs.
    rng = np.random.default_rng(7)
    worst_kkt = 0.0
    for _ in range(500):
        scores = rng.uniform(0.01, 1.0, size=8)
        caps = np.exp(rng.normal(math.log(1800.0), 0.55, size=8))
        budget = float(rng.uniform(0.1, 1.2) * caps.sum())
        x = waterfill(scores, caps, budget)
        worst_kkt = max(worst_kkt, kkt_residual(scores, caps, budget, x))
    return {
        "label": "synthetic",
        "train_scenarios_per_regime": train_per_regime,
        "held_out_scenarios_per_regime": test_per_regime,
        "regimes": list(REGIMES),
        "worst_kkt_residual_500_random_cases": worst_kkt,
        "contenders": results,
        "default_weight_sensitivity_regret_delta": sensitivity,
        "uncertainty": uncertainty_simulation(),
    }


if __name__ == "__main__":
    print(json.dumps(run_study(), indent=2))
