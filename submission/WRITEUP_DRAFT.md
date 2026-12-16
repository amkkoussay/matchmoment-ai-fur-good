# MatchMoment: a low-cost sponsor-engagement and allocation prototype for animal rescue

## Problem and product

Rescue groups need attention and funding at the same time. A generic donation button does not explain which animals or needs should receive attention, while small shelters often have limited time to manage campaigns. MatchMoment explores a digital workflow that combines an adoption-risk signal, a transparent allocation rule, and community actions linked to a capped sponsor-match scenario.

The demo has three connected parts. First, a visitor or shelter operator can submit a fresh CSV of animal listings; the model estimates the historical probability that each listing belongs to the `AdoptionSpeed == 4` class. Second, a rules-based planner combines adoption risk with supply-runway, funding-gap, and campaign-reach inputs to preview a capped allocation across shelter profiles. Third, visitors can save, share, or support an animal. The server deduplicates accepted actions and calculates a simulated sponsor match within a fixed pool.

The first-payer hypothesis is a pet-care brand or corporate social-responsibility sponsor purchasing a bounded digital campaign. The shelter or rescue group would be the beneficiary; pet lovers provide campaign engagement. This buyer hypothesis has not yet been validated through a sponsor interview or commitment.

## Data science and validation

The bundled `HistGradientBoostingClassifier` uses 19 numeric-coded tabular features from the historical PetFinder Adoption Prediction Kaggle competition dataset (2019). It was trained on 14,993 labeled records. This is external legacy data, not the AI Fur Good starter dataset. The project target is `AdoptionSpeed == 4`, interpreted as not adopted within 100 days.

On a stratified 80/20 historical holdout (2,999 records), the model achieved ROC-AUC 0.761, Average Precision 0.554, and Brier score 0.166. The positive-class base rate was 28.0%; 65.2% of the model's highest-risk decile had the positive label. For comparison, a prior-only baseline reached AUC 0.500 and Logistic Regression reached AUC 0.732. Existing pooled out-of-fold checks report AUC 0.770 for stratified five-fold validation and 0.743 for GroupKFold by `RescuerID`.

These are internal historical-data results, not external validation on present-day shelters, current animal inventory, Malaysian rescue operations, Tunisian shelters, donor behaviour, or fundraising outcomes. The model does not predict donation propensity, medical urgency, or the causal effect of a sponsor intervention. The public Notebook must be run end-to-end and its outputs checked before these figures are used in the final entry.

## Sponsor mechanism and money flow

In the prototype, each accepted action is assigned a product-rule weight: Save = 2 points, Share = 5 points, and Support = 3 points. The default scenario uses a simulated USD 0.05 per point and a capped USD 2,500 campaign pool. These are demo values, not a sponsor offer or a fundraising forecast. The allocation planner is a separate transparent rule: 40% supply-runway urgency, 35% average adoption risk, 15% funding gap, and 10% campaign reach, with each shelter capped at the lower of its funding gap and match cap.

A production path would require a sponsor to pre-fund a digital campaign pool through an approved payment provider; a shelter or rescue group would pass recipient checks and supply evidence for its needs; eligible engagement would be validated under the campaign's agreed rules; and a published ledger would record each match, allocation, payout, and receipt. The proposed first recipient is a vetted rescue organisation selected by the sponsor and the platform. No payment provider, sponsor account, shelter payout, recipient verification, or receipt flow is implemented in this build. Sponsor budget, points, matches, and payouts are simulated. No donation is collected and no money moves.

## Functionality, safeguards, and cost

The Flask application scores fresh CSV inputs and returns the individual model scores. Uploaded rows are stored in the shared demo workspace and visible to other visitors, so the public demo instructs users to submit synthetic, non-sensitive records only. Public uploads are capped at 500 rows and 8 MB, must use the expected feature schema, and can reference only the included illustrative shelter profiles. Unknown profiles are rejected rather than assigned invented needs. The public sandbox uses a signed anonymous browser session, stores an HMAC-derived session identifier, rejects a repeated action for the same animal and action within 24 hours, and applies configurable per-session and per-network limits. These controls reduce simple duplicate activity; they are not identity verification, CAPTCHA, or robust bot prevention. A successful share/clipboard flow does not prove that a post reached an audience.

The model runs locally on CPU and does not call a paid inference API. However, a live production host has not been deployed and its bill has not been measured. The included cost calculator is an editable scenario tool, not a cost study. The final submission must replace assumptions with the measured hosting bill and inference/resource use per 1,000 active users, then compare those costs with a sponsor contribution estimate supported by evidence.

## Limitations and next validation step

All six shelter profiles, 25 preloaded animal records, and operating-need values in the demo are fictional. The historical data contains no verified current shelter stock, operating needs, donor histories, sponsor pledges, or donation outcomes. There is no confirmed shelter partner, no committed sponsor, and no proven financial impact. The immediate next validation step is to obtain permissioned need data from one rescue organisation and test the proposed sponsor campaign with a prospective payer, without presenting either as a partner until confirmed.

## Links to complete before submission

- Live demo: **[ADD HOSTED DEMO URL AFTER DEPLOYMENT]**
- Public Kaggle Notebook: **[ADD PUBLIC NOTEBOOK URL AFTER RUNNING IT]**
- Public source repository: **[ADD PUBLIC REPOSITORY URL]**
- Walkthrough video (≤3 minutes): **[ADD YOUTUBE URL]**
