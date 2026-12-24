# MatchMoment — model validation results

Updated: 24 December 2026.

## Data and target

The model uses 14,993 labeled rows from the historical **PetFinder Adoption Prediction** Kaggle competition dataset (2019), not the AI Fur Good starter dataset. It uses 19 numeric-coded tabular features. The project target is `AdoptionSpeed == 4`, interpreted as not adopted within 100 days. The dataset contains no current shelter inventory, donor behaviour, sponsor pledges, payment outcomes, or intervention effects.

## Stratified held-out comparison

A stratified 80/20 split with `random_state=42` produces 2,999 validation rows.

| Model | ROC-AUC | Average Precision | Brier | Positive rate in highest-risk 10% |
|---|---:|---:|---:|---:|
| Prior-only baseline | 0.500 | 0.280 | 0.202 | 32.1% |
| Logistic Regression | 0.732 | 0.502 | 0.175 | 59.9% |
| HistGradientBoosting | **0.761** | **0.549** | **0.167** | **64.5%** |

The positive-class prevalence is 28.0%. The 64.5% top-decile figure means that 64.5% of records ranked in the highest-risk tenth had the positive label; it does not mean that the model identifies 65.2% of every positive record.

## Pooled out-of-fold validation

All preprocessing is refitted inside each fold. `RescuerID` is used only to define grouped folds and is not a model feature.

| Protocol | ROC-AUC | Average Precision | Brier | Positive rate in highest-risk 10% |
|---|---:|---:|---:|---:|
| Stratified 5-fold | **0.768** | 0.562 | 0.165 | 66.8% |
| GroupKFold by RescuerID | **0.750** | 0.528 | 0.169 | 62.3% |

The grouped result is a stricter unseen-rescuer robustness check, not external validation on a shelter network. Regularized hyperparameters (`params.json`: learning_rate 0.05, max_leaf_nodes 15, min_samples_leaf 40, l2 0.1) were selected on this grouped protocol, improving GroupKFold AUC from 0.743 to 0.750, AP from 0.518 to 0.528, and Brier from 0.171 to 0.169; the stratified holdout AUC was unchanged at 0.761 while its AP moved from 0.554 to 0.549. Because selection used the grouped folds, treat 0.750 as a selection-set estimate, not an untouched test result. Reproduce with `python evaluate_groupkfold.py --data real-data/train.csv`.

## Scope and interpretation

The classifier estimates only the historical `AdoptionSpeed == 4` label. It does not predict donation propensity, animal medical urgency, sponsor conversion, funding uplift, or the causal effect of a sponsor intervention. The shelter allocator is a separate, transparent heuristic. Validate on permissioned, current partner-shelter data before operational use.

## Runtime

The artifact was retrained with the pinned library runtime (NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3; recorded in `models/adoption_model_metrics.json`). CI runs Python 3.13. The app rejects a mismatched scikit-learn version instead of silently loading the serialized pipeline under an untested runtime.
