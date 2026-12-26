# Allocation optimization study (synthetic, labelled)

The prioritization rule combines supply-runway urgency (40%), average
adoption risk (35%), funding gap (15%), and campaign reach (10%) from
`params.json`, then distributes a sponsor pool proportionally to the
resulting priority score under per-profile caps (`app.allocate_budget`).
This document records what is now proven or measured about that rule, and
what still is not. **Every number below comes from
`python allocation_study.py` on synthetic scenarios. No real shelter data,
no donation behaviour, and no funding outcome is measured anywhere here.**
The weights remain a product rule, not a learned donation model.

## 1. The allocator is optimal for its stated objective (proof)

Given priority scores `s_i`, capped proportional water-filling is the exact
solution of

```
maximize  sum_i s_i * log(x_i)
subject to sum(x) <= budget,  0 <= x_i <= cap_i
```

i.e. it equalizes marginal value `s_i / x_i` across uncapped profiles while
respecting every cap — the standard fairness/efficiency compromise for
splitting a pool by priority. This is verified, not just asserted:

- KKT conditions checked numerically on 500 random cases: worst residual
  **3.6e-12** (float noise).
- A unit test confirms the allocator beats brute-force grid search on a
  small case, and that the continuous study allocator agrees with the
  shipped cent-rounding allocator in `app.py` to within 0.05 currency units.

So the *distribution mechanism* is optimal given the scores. The open
question was the scores themselves — the 40/35/15/10 weights.

## 2. Are 40/35/15/10 the right weights? (synthetic robustness study)

There is no labelled real outcome data to learn weights from:
`real-data/train.csv` (the 2019 PetFinder training file) is not distributed
with this repository, and it contains animal listings, not shelter funding
outcomes. Inventing a single "true need" function and tuning to it would be
circular, so the study instead tests robustness across a **family of six
plausible synthetic need regimes** (balanced-linear, supply-critical,
risk-critical, supply×risk interaction, gap-dominant, reach-matters; exact
formulas in `allocation_study.true_need`), each with idiosyncratic need no
feature observes. Utility is saturating (`need * (1 - exp(-x / (0.5*cap)))`,
an assumption), and the exact optimal allocation per scenario is computed by
marginal-utility equalization, so **regret** — relative utility loss versus
that optimum — is measured against a real optimum, on 200 held-out
scenarios per regime that the weight search never saw. Weights were searched
on a 0.05-step simplex grid over 120 training scenarios per regime.

Held-out mean regret (lower is better; 0 would mean matching the
need-aware optimum):

| Weights | Mean regret | Worst regime |
|---|---|---|
| **Default 40/35/15/10** | **1.49%** | 1.82% |
| Searched mean-optimal 35/40/15/10 | 1.49% | 1.82% |
| Searched minimax 40/45/10/5 | 1.51% | **1.75%** |
| Equal 25/25/25/25 | 1.69% | 2.29% |
| Supply only | 3.43% | 5.69% |
| Risk only | 3.50% | 4.87% |

Per-regime regret for the default weights ranges from 0.87%
(balanced-linear) to 1.82% (risk-critical). Sensitivity: shifting any single
default weight by ±0.10 (renormalizing the rest) changes pooled held-out
regret by at most **0.04 percentage points** — the objective surface is flat
near the default, so small weight changes neither help nor hurt materially
under these regimes.

**Conclusion:** within this synthetic family, 40/35/15/10 is already
essentially optimal — the searched optimum (35/40/15/10) ties it on held-out
data, and the minimax variant trades 0.02pp of mean regret for 0.07pp of
worst-regime regret. The weights are therefore **kept unchanged**, now with
a measured justification instead of only a product intuition. This says
nothing about real shelters: if real labelled outcome data ever exists, the
weights should be re-estimated from it and this study retired.

## 3. Uncertainty: allocations as ranges, not point numbers

`uncertainty_simulation` perturbs the four input scores of a synthetic
six-profile example (budget 2500, assumed noise sd 0.05–0.08 per feature —
assumptions, not measured errors; risk gets the widest noise because it is a
model score) over 4000 seeded Monte Carlo draws:

| Profile | Point | Mean | p10 | p90 | P(ranked first) |
|---|---|---|---|---|---|
| A | 466.05 | 465.66 | 432.03 | 499.21 | 0.427 |
| B | 424.74 | 424.95 | 391.32 | 458.78 | 0.055 |
| C | 466.80 | 466.31 | 433.16 | 499.28 | 0.436 |
| D | 349.63 | 349.24 | 315.99 | 382.07 | 0.000 |
| E | 432.63 | 433.45 | 401.18 | 467.35 | 0.082 |
| F | 360.15 | 360.40 | 327.56 | 392.99 | 0.000 |

No profile is capped in this example (P(capped) = 0 for all six). The honest
reading: input-score noise of this size moves each allocation by roughly
±35 currency units (p10–p90), and the top rank between profiles A and C is
genuinely uncertain (43% vs 44%) even though their point allocations differ.
Presenting one exact number per profile overstates what the inputs support;
ranges are the defensible presentation.

## 4. What is deliberately NOT claimed

- **No calibration curve, subgroup analysis, or permutation importance for
  the adoption model.** Those need the historical training data
  (`real-data/train.csv`), which is absent locally and not redistributed.
  The validation figures in `docs/model-validation-results.md` stand as
  previously measured; nothing new is invented here. With the CSV present,
  `evaluate_groupkfold.py` is the place those analyses belong.
- **No donation, fundraising, or causal claim.** The synthetic "need" and
  "utility" are modelling assumptions for stress-testing a product rule.
- **No claim the regimes cover reality.** Six hand-chosen regimes plus noise
  is a robustness check, not evidence about real shelter need.

## Reproduce

```bash
python allocation_study.py   # prints every number above as JSON (~1-2 min)
python -m unittest discover -s tests
```
