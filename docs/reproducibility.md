# Reproducibility

## Environment

Python 3.13 with the fully pinned runtime in `requirements.lock`
(direct and transitive dependencies). `requirements.txt` lists the direct
dependencies; CI installs `requirements.lock` and runs the test suite on
every push and pull request (`.github/workflows/ci.yml`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.lock
python -m unittest discover -s tests -v
```

## Parameters

`params.json` is the single checked-in source for model hyperparameters,
validation settings (holdout size, seeds, GroupKFold splits and group
column), the transparent allocation weights, and demo sponsor defaults.
Deployment secrets and paths stay in environment variables (`.env.example`);
they never belong in `params.json`.

## Data source

The model is trained on the labeled tabular `train.csv` from the historical
**PetFinder Adoption Prediction** Kaggle competition (2019):
<https://www.kaggle.com/competitions/petfinder-adoption-prediction>

- 14,993 labeled rows, 19 numeric-coded tabular features.
- Target: `AdoptionSpeed == 4`, interpreted by this project as not adopted
  within 100 days.
- This is external legacy data, not the AI Fur Good starter dataset.
- The CSV is **not redistributed** in this repository. Obtain it from the
  original competition after reviewing and accepting its data terms, then
  place it at `real-data/train.csv`. See `docs/data-inventory.md` for the
  recorded checksums and provenance.
- The dataset contains no donations, sponsor pledges, payment outcomes, or
  intervention effects, so nothing here validates fundraising claims.

## Retrain

```bash
python train_real.py --skip-pawpularity
```

This evaluates dummy/logistic/HistGradientBoosting candidates on a
stratified 80/20 holdout, refits the selected pipeline on all rows, and
writes `models/adoption_model.joblib` plus
`models/adoption_model_metrics.json`. The bundled
`models/adoption_model.joblib.b64` is the same artifact stored as base64
text with a recorded SHA-256; the app verifies the checksum before use.

## Grouped validation

```bash
python evaluate_groupkfold.py --data real-data/train.csv
```

This refits all preprocessing inside each fold and reports pooled
out-of-fold ROC-AUC, average precision, Brier score, and top-decile
positive rate for stratified K-fold and for GroupKFold by `RescuerID`
(groups never straddle a fold; `RescuerID` is not a model feature).
Recorded results are in `docs/model-validation-results.md`. These are
internal checks on historical data, not external validation on current
shelters.
