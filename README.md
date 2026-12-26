# MatchMoment v0.5

**Every match should matter.** MatchMoment is a low-cost digital sponsorship prototype for animal rescue: it uses a historical adoption-risk model to prioritize animal visibility, a transparent rules engine to preview sponsor-pool allocation, and a community workflow that demonstrates capped sponsor matches.

> **Honest demo boundary:** MatchMoment is a working prototype, not a live fundraising service. The six shelter profiles, all shelter-need figures, preloaded animal scores, sponsor pool, and engagement-to-money rules are illustrative. No shelter partnership is confirmed, no sponsor has committed funds, no payment is collected, and no money is transferred.

## What works in this build

1. **Fresh-input ML inference.** Upload a CSV with the 19 PetFinder tabular features. Its `HistGradientBoostingClassifier` scores each row and stores the output against one of the six fictional Malaysian demo profiles. The app returns a downloadable result CSV.
2. **Transparent prioritization.** The allocator combines supply-runway urgency (40%), average adoption risk (35%), funding gap (15%), and campaign reach (10%). It shows allocations under each profile's cap and displays any unused pool. This is a product rule, not a learned donation model. The capped proportional distribution is provably optimal for its stated objective (KKT-verified), and a labelled-synthetic robustness study (`allocation_study.py`, `docs/allocation-optimization.md`) found the 40/35/15/10 weights essentially optimal across six synthetic need regimes — held-out mean regret 1.49% versus the need-aware optimum, tied with the searched optimum 35/40/15/10 — so the weights are kept, with Monte Carlo ranges showing how input-score noise moves each allocation. Synthetic study only: no real shelter or donation outcome is measured.
3. **Community-engagement sandbox.** Visitors can save, share, or support an animal. The app deduplicates repeated actions, applies per-session and per-network limits, and calculates a simulated sponsor match within a fixed pool. No money moves.
4. **Cost scenario calculator.** Hosting and inference assumptions are editable. Results are planning estimates only; no production hosting bill has been measured.
5. **Public-demo protections.** Mutating management routes require a configured admin token and CSRF token; management actions are disabled when no admin token is configured. Uploads have size/row limits, unknown shelters are rejected, and demo animal IDs cannot be overwritten.

## Model and evidence

The artifact used for hosted inference was trained on the **2019 PetFinder Adoption Prediction** competition's historical tabular training data. The trained artifact is bundled as checksum-verified base64 text (`models/adoption_model.joblib.b64`); see the note at the end. It is external legacy data, **not** the starter dataset supplied by the new AI Fur Good hackathon. AI Fur Good's description allows external data, but the source competition's use terms still apply. The source CSV is not redistributed in this public project package.

- Training rows: **14,993**.
- Features: **19 numeric-coded tabular fields**.
- Target: `AdoptionSpeed == 4`, treated by this project as not adopted within 100 days.
- Model: `HistGradientBoostingClassifier`.
- Stratified 80/20 held-out validation: **ROC-AUC 0.761**, **Average Precision 0.549**, **Brier score 0.167** on 2,999 historical holdout rows.
- Highest-risk decile: **64.5%** of that decile had the positive label; the overall positive-class rate was **28.0%**.
- The reproducible Notebook and `docs/model-validation-results.md` report pooled OOF checks: stratified 5-fold AUC **0.768**; `RescuerID` GroupKFold AUC **0.750** (regularized hyperparameters in `params.json`, selected on the grouped unseen-rescuer protocol; reproduce with `evaluate_groupkfold.py`).

### Domain shift and cold-start plan

The model was trained on 2019 Malaysian PetFinder listings, so its scores are a starting prior, not a local truth: breed/state codes, fees, shelter capacity, seasonality, and adopter behaviour in Tunisia (or any new region) will differ. The cold-start plan is therefore staged. First, a new shelter runs in shadow mode: scores only order visibility, staff decisions stay authoritative, and every listing records intake date, outcome, and days-to-adoption. Second, once a shelter has a few hundred labelled local outcomes, we recalibrate the score threshold and intercept on local data and report calibration by species and age band before any allocation weight depends on it. Third, with enough local history, retrain on pooled multi-shelter data with shelter-level validation (GroupKFold by shelter, mirroring the `RescuerID` check above), keep the 2019 model as a fallback, and only promote a local model when it beats that fallback on held-out shelters. Until then, no score is presented as a local adoption probability.

These figures describe validation within the old dataset. They are **not** external validation on current shelters, modern inventory, Tunisia, donor behaviour, or fundraising outcomes. The model does not predict donations, medical urgency, or the causal effect of sponsor funding. The unlabeled legacy test file has no ground-truth labels, so no accuracy metric is claimed for it.

## Intended funding model (hypothesis, not a live service)

The first proposed payer is a pet-care brand or corporate social-responsibility sponsor purchasing a capped digital campaign. A shelter or rescue group would be the beneficiary; pet lovers would participate through meaningful campaign actions. In a production design, a sponsor would pre-fund a campaign pool, eligible actions would be validated under agreed rules, and a published allocation ledger would direct funds to a vetted recipient account with receipts and reconciliation.

That payer, partner, and payment path have **not** been validated or integrated in this prototype. Current engagement events and matching values are simulated. Browser share completion does not prove that a post reached an audience; anonymous sessions do not prove a person's identity. The demo uses these limits explicitly rather than claiming verified impact.

## Run locally

Requires Python **3.13**. `requirements.lock` pins direct and transitive dependencies to the versions matching the serialized model artifact; `params.json` holds model, validation, and allocation parameters. See `docs/reproducibility.md`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
python app.py
```

Open `http://127.0.0.1:5000`. A fresh SQLite database is created automatically. The database is deliberately not included in this package, so the six illustrative profiles are seeded on first launch.

The trained artifact ships as `models/adoption_model.joblib.b64` and is decoded after checksum verification on first use, so fresh-CSV scoring works after a plain clone. Regenerating it from the permitted historical training data is documented in `docs/reproducibility.md`.

For Windows, run `setup.cmd` once and then `run.cmd`.

## Score a fresh CSV

Open **Adoption risk** and upload `static/raw_animal_template.csv`. The template contains synthetic examples, not real animal records. Required columns:

```text
animal_id,shelter_name,Type,Age,Breed1,Breed2,Gender,Color1,Color2,Color3,MaturitySize,FurLength,Vaccinated,Dewormed,Sterilized,Health,Quantity,Fee,State,VideoAmt,PhotoAmt
```

Optional: `name`, `species`. Feature values should use the numeric coding of the historical PetFinder tabular dataset. Blank values are permitted; non-numeric, infinite, or negative values are rejected. Each row must contain at least five usable features. Uploads are limited to 500 rows and 8 MB. `shelter_name` must match one of the fictional demo profiles; unknown shelter-needs data are not invented.

The score is the estimated probability of the historical label `AdoptionSpeed == 4`. It is not a medical, welfare, donation, or present-day local adoption probability.

## Public-demo safeguards and deployment notes

- A signed, server-issued anonymous browser session is used for deduplication; only an HMAC-derived session identifier is stored with an event.
- One action of the same type for the same animal and session is accepted per 24 hours; 30 accepted actions per session per 24 hours; 120 activity events per network per 24 hours by default.
- Model uploads are limited to 8 per network per 24 hours by default. Allocation previews are limited to 60 per network per hour.
- These are **abuse-friction controls**, not identity verification, CAPTCHA, or robust bot prevention. VPNs, multiple browsers, and coordinated actors can bypass them; shared networks may also be rate-limited together.
- Management endpoints are disabled unless `MATCHMOMENT_ADMIN_TOKEN` is configured. When enabled, they require a Bearer token and CSRF token.
- On HTTPS, set `MATCHMOMENT_COOKIE_SECURE=1` and a stable, high-entropy `MATCHMOMENT_SECRET_KEY`.
- If the host is behind exactly one trusted reverse proxy that overwrites `X-Forwarded-For`, set `MATCHMOMENT_TRUST_PROXY=1`. Do not enable it behind an untrusted proxy.
- Mount persistent storage for `MATCHMOMENT_DB`, and keep the single Gunicorn worker in the provided Procfile/Docker command. The bundled SQLite database is suited to a small demo, not high-concurrency production traffic.

See `.env.example`, `docs/deployment.md`, and `Procfile` / `Dockerfile` for deployment configuration.

## Tests

Run:

```bash
python -m unittest discover -s tests -v
```

CI (`.github/workflows/ci.yml`) installs `requirements.lock` on Python 3.13 and runs the suite on every push and pull request. The tests cover the bundled model contract, checked-in parameters, fresh CSV inference, allocation caps, allocator optimality (KKT/brute-force) and the synthetic weight/uncertainty study, CSRF, disabled admin routes, session-level deduplication, unknown-shelter rejection, malformed feature rejection, and security headers.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/api/demo/session` | Start anonymous session and issue CSRF token |
| GET | `/api/dashboard` | Illustrative shelters, animals, and workspace totals |
| GET | `/api/community/dashboard` | Simulated engagement and sponsor-match totals |
| GET | `/api/model/status` | Model metadata and stored historical validation metrics |
| POST | `/api/animals/score` | Score a new raw CSV (CSRF required) |
| POST | `/api/engagements` | Record a deduplicated demo action (CSRF required) |
| POST | `/api/allocate` | Generate a capped allocation preview (CSRF required) |
| POST | `/api/sponsor/settings` | Admin-only scenario settings (CSRF + Bearer token) |
| POST | `/api/animals/import` | Admin-only precomputed scores import (CSRF + Bearer token) |
| POST | `/api/shelters/<id>` | Admin-only shelter input update (CSRF + Bearer token) |
| POST | `/api/reset-demo` | Admin-only reset (CSRF + Bearer token) |

## Competition deliverables still requiring account-side work

This package includes a reproducible Notebook, a Writeup draft, and a 2:40 video storyboard. This GitHub repository is the public source release of MatchMoment v0.5. The live web demo is published at https://matchmoment-ai-fur-good.vercel.app and product screenshots were captured from that deployed demo. The reproducible Kaggle Notebook is included in `notebooks/` but is not yet published publicly on Kaggle (pending Kaggle phone verification). The final submission video has not been recorded yet. See `docs/competition-readiness.md` and `submission/WRITEUP_DRAFT.md` before final submission.

> **Model artifact included:** `models/adoption_model.joblib.b64` is the trained 207 KB artifact stored as base64 text (SHA-256 `cc775f6d80c5ab23827f675c2458988436076b778acd39b255380536efc4361f`). On first use the app verifies the checksum, decodes it to `models/adoption_model.joblib`, and scores CSVs immediately after a plain `git clone` — no Kaggle download or retraining needed. Regenerating it with `python train_real.py` remains possible but requires the historical PetFinder tabular training CSV, which is not redistributed here (see `real-data/README.md`). The AI-generated cover artwork `media/matchmoment-cover.png` (2.3 MB) is still not part of this source snapshot; `SHA256SUMS.txt` records the checksums of the original v0.5 package files.
