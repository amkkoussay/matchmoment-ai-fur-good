# MatchMoment — demo video storyboard (target: 2:40)

Record the live hosted demo only after deployment tests pass. The final video must be 3:00 or shorter. Keep the visible “SIMULATION · NO PAYMENTS” disclosure on screen during the community workflow.

| Time | Screen / action | Narration |
|---|---|---|
| 0:00–0:15 | MatchMoment overview | “MatchMoment combines historical adoption-risk ranking with a transparent sponsor-allocation preview and a community funding sandbox.” |
| 0:15–0:48 | Adoption risk page; upload `raw_animal_template.csv`; show scored rows and downloaded results | Explain the 19-feature PetFinder model and the `AdoptionSpeed == 4` target. State that this is a historical external dataset, not the AI Fur Good starter data or a modern shelter forecast. |
| 0:48–1:15 | Shelter profiles and allocation preview | Explain the four allocation inputs and the per-shelter caps. Clearly label all shelter profiles and need figures as fictional test data. |
| 1:15–1:48 | Community page; perform Support / Save / Share | Show the accepted action and capped simulated match. Say that sponsor pool, engagement points and matching are simulated; no money is collected or transferred. Describe basic duplicate/rate controls without calling them identity verification. |
| 1:48–2:10 | Cost estimate | Show how assumptions affect cost per 1,000 users. State explicitly whether the shown costs are measured or hypothetical; in the current build they are hypothetical. |
| 2:10–2:30 | Kaggle Notebook validation section | Show baseline comparison, held-out metrics, OOF checks and one limitation. Do not claim external shelter validation or score an unlabeled test set. |
| 2:30–2:40 | Public links | Display the live demo, public Notebook and repository. Insert only links that have been published and tested. |

## Capture checklist

- [ ] Start from a clean database and use the synthetic template rows.
- [ ] Test the demo from a new browser session.
- [ ] Avoid exposing API tokens, credentials, personal data, or private data files.
- [ ] Show the explicit simulation labels when discussing sponsor matches.
- [ ] Match the metrics shown in the video to the final public Notebook output.
- [ ] Keep runtime below 3 minutes and confirm links are readable.
