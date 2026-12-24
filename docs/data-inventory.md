# Data inventory and provenance

Last reviewed: 16 December 2026.

## Model training source

The model artifact used by the hosted demo was trained from the historical **PetFinder Adoption Prediction** Kaggle competition dataset (2019), specifically its labeled tabular `train.csv` file. This is an external legacy dataset, not the starter dataset for the 2026–2027 AI Fur Good hackathon. The trained artifact is bundled as checksum-verified base64 text (`models/adoption_model.joblib.b64`); see `docs/reproducibility.md` for retraining.

The historical source CSV has 14,993 labeled rows and 19 numeric-coded tabular features. The target used by MatchMoment is `AdoptionSpeed == 4`, interpreted by the project as not adopted within 100 days. The model does not use images, free-text descriptions, `PetID`, or `RescuerID` as model features. `RescuerID` is used only to define the grouped validation split; it is not a model feature.

- Source competition: <https://www.kaggle.com/competitions/petfinder-adoption-prediction>
- Training CSV SHA-256 in the private working copy: `589f0edc5cac690b64e123528025f7a5a571ffa096f620260187917b1c7c6e2b`
- Legacy unlabeled test CSV SHA-256 in the private working copy: `49839d898e4b5db68bddf8d8876d29233eb0b10c5cc23963296d964f0ca17ac9`
- Legacy unlabeled test rows: 3,972; there is no `AdoptionSpeed` target column, so it cannot support accuracy metrics.

The historical source CSV and legacy test CSV are intentionally **not included** in the distributable project archive. Download or attach the source through Kaggle only after reviewing and accepting the source competition's applicable rules. Do not redistribute the source data or derived files unless the terms permit it.

## Synthetic application data

The default app database seeds six fictional shelter profiles in Malaysian cities and 25 fictional animals. The city labels are real places; the shelter names, operating figures, needs, and animal records are made-up test fixtures. They are not partner organisations or verified needs.

`static/raw_animal_template.csv` contains three synthetic rows designed to exercise the app's inference workflow. The examples do not represent actual animals or a present-day PetFinder listing. They use the historical dataset's feature schema only.

## What is not in the dataset

The source records do not include current shelter inventory, food or medical supply runway, verified operating costs, donor histories, donations, sponsor pledges, payment outcomes, or causal outcomes from funding interventions. No claim about fundraising uplift or donor propensity is supported by this dataset.

## AI Fur Good boundary

AI Fur Good's public description allows the use of external and synthetic data, provided the submission explains how each source is used and how outputs are produced. The project does not scrape or query the live PetFinder.my website or app. Source-data permissions still need to be respected independently of the new hackathon's rules.
