# fraudlab v0.1 tasks

## Done-definition (agent work only; Amir gates G1 to G6 are out of scope)

v0.1 is done when all of these were run and seen:
- [x] `pip install dist/fraudlab-*.whl` in a fresh venv works and `fraudlab.make("<scenario>")` returns data.
- [x] `pytest` green; ruff clean.
- [x] Every notebook executes top to bottom in a clean venv (nbclient or papermill), and on GitHub Actions in the private repo (green run seen).
- [x] `mkdocs build --strict` passes.
- [x] `gitleaks detect` clean across the whole history.
- [x] IP and claims check written (outside the repo, see the brief) with no open overlap.
- [x] README GIF rendered and its frames looked at.
- [x] Everything committed and pushed to the private `ashachar/fraudlab`.

Out of scope (Amir gates): G1 make public and Pages, G2 launch posts, G3 Kaggle and Hugging Face publish,
G4 third-party PRs and pitches, G5 rkbench release, G6 arming the outreach play. PyPI publish rides with G1.

## Steps

- [x] 1. Design note: scenarios, entity model, label process (chargeback delay, friendly fraud, alert-only labels), cost model, defaults with sources or "illustrative" labels.
- [x] 2. `fraudlab.sim`: four scenarios (card-not-present with card testing; instant payments and APP scams with mule chains; account takeover with payout-method change; sign-up and promo abuse), entity graph, export to Parquet and CSV.
- [x] 3. `fraudlab.features`: point-in-time rolling and velocity features, with a leakage test.
- [x] 4. `fraudlab.eval`: time split with label maturity, recall at alert budget, dollar recall, false positives per true positive, per-typology recall, per-event scoring time.
- [x] 5. Baselines: rules, gradient boosting, IsolationForest; reproducible score table.
- [x] 6. Notebook "The creditcard.csv trap" (random split versus honest backtest), Colab badge, README GIF from its real numbers.
- [x] 7. Three to five case notebooks from the Missed Signals backlog (`~/Projects/riskernel/youtube/CHANNEL.md` section 4).
- [x] 8. `LANDSCAPE.md`: datasets with critique, open-source tools, paper lists (linked), regulation, neutral vendor map with Riskernel disclosed.
- [x] 9. Front door: README, docs site (mkdocs-material), CITATION.cff, CONTRIBUTING, LICENSE files, CI workflows, 15 to 20 good-first-issue tickets (in the private repo).
- [x] 10. IP and claims check; secret scan; final gates.
