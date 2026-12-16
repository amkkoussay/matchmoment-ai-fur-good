# MatchMoment — AI Fur Good submission readiness

Last checked: 16 December 2026. This is a working checklist, not a guarantee of eligibility or a prediction of placement. The official Kaggle competition page and rules take precedence if any detail changes.

## Competition requirements captured from the official brief

- Submission deadline: 28 February 2027, 23:59 UTC (1 March 2027, 00:59 in Tunisia, UTC+1).
- Entry / team merge deadline: 21 February 2027.
- One Kaggle Writeup per team, up to 1,500 words.
- Media gallery: cover image, product screenshots, and a YouTube walkthrough of 3 minutes or less.
- Public Kaggle Notebook, linked live digital fundraising system that judges can test on fresh inputs, and public GitHub repository if the system code lives outside the Notebook.
- Explain the payer, how funds reach recipients, which sponsor/payment hooks are simulated, model validation, and estimated monthly hosting plus inference cost per 1,000 active users relative to expected funds raised.
- Do not scrape or query the live PetFinder.my website or app.
- Evaluation weights: Data Science & Modeling 30%; Impact & Viability 30%; Functionality & UX 20%; Operating Cost & Margin 10%; Writeup & Demo 10%.
- The video is used for the initial Top 100 screen before technical checks.

Official brief: <https://www.kaggle.com/competitions/petfinder-ai-fur-good>.

## Current project state after v0.5 cleanup

| Requirement | Status | What is true today |
|---|---|---|
| Working product | **Public demo available** | The Vercel demo is reachable. The repository does not verify durable storage for its SQLite state, so treat uploads and engagement totals as temporary and use synthetic inputs only. |
| Data science | **Model integrated** | Historical PetFinder Adoption Prediction (2019) data, not AI Fur Good starter data. Model targets non-adoption within 100 days; not donation propensity. |
| Reproducible Notebook | **Draft included** | Notebook source is updated with external-data provenance and reduced CV parallelism. It still must be attached to the correct Kaggle data input, run end-to-end, and published. |
| Community-to-funding | **Simulation only** | Actions, points, sponsor pool, and match values are simulated. No sponsor, payment provider, payout, or recipient is connected. |
| Shelter impact | **Not validated** | Six fictional Malaysian demo profiles and invented operating inputs; no shelter partner or need evidence. |
| Abuse controls | **Basic friction implemented** | CSRF, signed anonymous session, HMAC session identifier, duplicate prevention, and rate limits. No identity proof, CAPTCHA, or robust bot detection. |
| Cost and margin | **Scenario only** | The cost calculator is editable; no production host bill, measured inference load, or verified funding estimate exists. |
| Submission media | **Partially prepared** | Write-up draft, 2:40 storyboard, and an AI-generated cover image are included. The README says deployed-demo screenshots were captured, but they are not included in this repository. The final walkthrough video and Kaggle media gallery are still pending. |

## What the product actually does

MatchMoment combines three separate components:

1. A historical classifier estimates whether a listing resembles examples labeled `AdoptionSpeed == 4` in the old dataset.
2. A transparent prioritization rule combines synthetic shelter supply inputs, average adoption-risk scores, funding gap, and campaign reach to preview a capped allocation.
3. A public sandbox records save/share/support actions and computes a simulated sponsor match, with basic duplicate and rate checks.

The classifier is not a donation model. The allocation formula is not learned. The engagement points are product rules. The demo does not collect or transfer money. The source data does not substantiate sponsor conversion, donations, or intervention effects.

## Recommended positioning

- Main track: low-cost, data-backed sponsor allocation and community-engagement prototype.
- Strongest category hypotheses: **Budget Deployment** (classical CPU model and no inference API fee) and **Community Engagement** (bounded, deduplicated action-to-match sandbox).
- These are target categories, not an assessment that the project currently qualifies to win either award. Budget advantage must be measured in a deployed environment; community engagement requires real validation and abuse testing.
- First payer hypothesis: a pet-care brand or CSR sponsor funding a capped digital campaign. This is a hypothesis only; no buyer interview or commitment is included.

## Highest-priority gaps before submission

1. Get permissioned evidence from one real rescue/shelter: the actual need data, how it is updated, and who can receive funds.
2. Validate the payer hypothesis with a sponsor/brand conversation and document what the sponsor would pay for. Do not invent a sponsor commitment.
3. Define the real money path (pre-funded campaign, eligible action rules, recipient vetting, payout, receipt/reconciliation). Decide which pieces remain simulated and label them.
4. Run the public Notebook end-to-end against the historical dataset input, verify the output metrics, and publish it. Confirm that the old data terms allow the intended use.
5. Deploy the web demo with a persistent database, HTTPS, stable secret, correct trusted-proxy configuration, and a limited public quota. Measure host and inference usage per 1,000 users.
6. Capture product screenshots from the hosted app and record a ≤3-minute demo video. The AI-generated cover is included in `media/`; finalize the Writeup under 1,500 words and insert only verified links/results.
7. Re-check Kaggle identity verification, eligibility, deadlines, payout requirements, and the official rules from the account used to submit.

## Deliverable checklist

- [ ] Join / accept rules and verify identity well before the entry deadline.
- [ ] Confirm whether any team registration is needed; do not assume individual vs team award logistics.
- [ ] Confirm permissions and terms for the legacy external dataset.
- [ ] Run the notebook end-to-end, publish the public Notebook, and link it from the Writeup.
- [ ] Publish the repository without raw competition CSVs, credentials, or private database files.
- [ ] Re-check the deployed demo with a fresh browser session and synthetic CSV input; verify persistence before describing the stateful workflow as reliable.
- [ ] Measure hosting and inference cost per 1,000 active users and state how it was measured.
- [ ] Verify the first payer, recipient and funding path; label every simulated hook.
- [ ] Capture product screenshots and cover image; record YouTube walkthrough ≤3 minutes.
- [ ] Keep Writeup ≤1,500 words; include notebook, GitHub and live demo links.
- [ ] Re-check the official competition page before 28 February 2027.
