# MatchMoment — model validation results

Updated: 16 December 2026.

## Data and target

The model uses 14,993 labeled rows from the historical **PetFinder Adoption Prediction** Kaggle competition dataset (2019), not the AI Fur Good starter dataset. It uses 19 numeric-coded tabular features. The project target is `AdoptionSpeed == 4`, interpreted as not adopted within 100 days. The dataset contains no current shelter inventory, donor behaviour, sponsor pledges, payment outcomes, or intervention effects.

## Stratified held-out comparison

A stratified 80/20 split with `random_state=42` produces 2,999 validation rows.

| Model | ROC-AUC | Average Precision | Brier | Positive rate in highest-risk 10% |
|---|---:|---:|---:|---:|
| Prior-only baseline | 0.500 | 0.280 | 0.202 | 32.1% |
| Logistic Regression | 0.732 | 0.502 | 0.175 | 59.9% |
| HistGradientBoosting | **0.761** | **0.554** | **0.166** | **65.2%** |

The positive-class prevalence is 28.0%. The 65.2% top-decile figure means that 65.2% of records ranked in the highest-risk tenth had the positive label; it does not mean that the model identifies 65.2% of every positive record.

## Pooled out-of-fold validation

All preprocessing is refitted inside each fold. `RescuerID` is used only to define grouped folds and is not a model feature.

| Protocol | ROC-AUC | Average Precision | Brier | Positive rate in highest-risk 10% |
|---|---:|---:|---:|---:|
| Stratified 5-fold | **0.770** | 0.564 | 0.163 | 67.2% |
| GroupKFold by RescuerID | **0.743** | 0.518 | 0.171 | 61.7% |

The grouped result is a stricter unseen-rescuer robustness check, not external validation on a shelter network. The reproducible Notebook rebuilds these results.

## Scope and interpretation

The classifier estimates only the historical `AdoptionSpeed == 4` label. It does not predict donation propensity, animal medical urgency, sponsor conversion, funding uplift, or the causal effect of a sponsor intervention. The shelter allocator is a separate, transparent heuristic. Validate on permissioned, current partner-shelter data before operational use.

## Runtime

The artifact was retrained in the pinned runtime: Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, and joblib 1.5.3. The app rejects a mismatched scikit-learn version instead of silently loading the serialized pipeline under an untested runtime.
