# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Round-5 review fixes. A documented regularised gradient boosting (`GradientBoostingTuned`: leaves of at least 200 rows, 80% row and column subsampling, 400 trees, fixed once) runs the four headline protocols over 10 seeds (`headline_tuned` in `results/results.json`) and is a `gb_pit_tuned` reference row in `results/bench_v1.md`; the label-noise gap in `ato_payout_change` stays large with it. The `*_known_fraud` ablation now reports the honest-model change with seed-paired intervals and states why the full model stays the headline anchor. The README opens with what fraudkernel is, then the most robust result and generated findings. Notebook 01 is retitled (file name unchanged). The R2 notebook's conclusion is computed from its own result table.
- Algogen appears only inside explanatory sentences. The social preview's feature row, the docs home page card heading and
  button now say "model proposes, code decides"; the `fraudkernel recipes` header is a sentence; the brand guards fail on
  "Powered by" and "Engine" label forms; the contributing guide and glossary state the rule.
- Brand wording. Algogen is the name of a field and a method term, not a trademark: every ™ after it is gone, `TRADEMARKS.md` is a plain names notice, and the brand guards now fail on a mark sign or on Algogen used as a product or company name, and allow the plural.
- Full-size results regenerated with the stationary trailing-window counts (`scripts/make_results.py` and `scripts/bench_reference.py`, 2,000,000 events, 10 seeds). With point-in-time features the random-split gap is now large in one of four worlds (`cnp_card_testing` +0.11, `ato_payout_change` +0.05); the README, notebook 01 and `results/` follow the new run.
- Algogen recipe R2 positive control rebuilt. Removing the rolling-count families from the `cnp_card_testing` baseline kept 0 of 6 grid proposals, because grid search ranks the whole grammar by univariate average precision and proposes `geo_km` aggregates, not the removed families. The control now runs the unchanged guard on `promo_abuse` (60,000 events), where the baseline has no `geo_km` feature and the grid's six proposals are all kept; R1/R2/R3 notebooks, `docs/algogen.md` and the README paragraph follow the executed outputs.
- Stationary count features. `E_n_prior` and `E_distinct_<O>` are now trailing 30-day counts (`[t - 30 d, t)`, strictly before the event, `TRAILING_WINDOW`), not counts since world start: the cumulative versions grew with world time, test rows carried about 2.6 times the train values, and a train-versus-test classifier separated the two windows at AUC 0.988 on the benchmark's own features. The column names are unchanged (as with `known_fraud`), so cassettes and saved models keep loading; the values change, so every reference score and README number is regenerated after this. The Algogen R1 and R2 recipes use the same stationary columns (their cassettes were re-recorded on them). The rule baseline's "new account" condition (`n_prior < 1`) now means no events in the last 30 days. See `docs/design.md` section 3.6d.
- Docs diagrams render offline. mkdocs-material fetched Mermaid from unpkg.com at view time, so a blocked or offline reader saw raw source; Mermaid 11.17.2 (MIT) is now vendored in `docs/assets/js/mermaid/` and wired through `extra_javascript`, and `tests/test_docs_mermaid.py` fails the gate if a page ships raw Mermaid source or a CDN loader. The README tagline is now generated from `results/results.json` by `scripts/render_readme.py` with named thresholds, and `tests/test_readme_tagline.py` guards it.
- Round-3 correctness fixes (run 4). `E_known_fraud` is now the count of fraud labels that arrived in the trailing 30 days (`KNOWN_FRAUD_WINDOW`), not since world start: the cumulative count grew with world time, so test rows carried several times the train value and the baseline lost recall on a feature bug. `bench.load` no longer hands out test-row labels in `task.labels` (labels arrived by the cutoff); the whole stream is `task.label_stream`, with `task.labels_before(t)` and `task.attach_labels(rows)` applying the arrival rule. The `gb_raw` reference now uses the real raw columns. `immature="drop_negatives"` (young confirmed frauds kept, young negatives dropped: a 100%-fraud recent slab) is now an alias of `"exclude"`, the whole immature window dropped; `honest_exclude` uses it. The headline now also reports the raw-columns-only model (`gradient_boosting_raw`) next to the point-in-time one. Every number in README, results and notebook 01 regenerated from scripts; the earlier `results/bench_v1.md` table is superseded by the regenerated one (same task spec, so the version string stays `fk-bench-v1`). R1 gets a positive control in a world where a precise rule exists.
- Wave 2 persona-review fixes. Entity ids are now randomly relabelled so no id range carries the label (realism bug fix; every number regenerated). Protocols are compared on the same final-period test rows over 10 seeds with spread. `dollar_recall` uses `loss_usd`. `honest_split(immature=...)`, case-level metrics, cluster bootstrap, `include_raw` features, column roles, `view="observable"`, `fraudkernel.bench` (`fk-bench-v0`). Audit: section 1 renamed to a stability check, empty labels accepted, capacity-limited threshold, full net-benefit curve, provenance block. README and docs no longer carry the inventor line or the 47 ms claim.
- Round-3 persona fixes. The shared test set is sampled by whole fraud case (no case is split between test and non-test); `dollars_prevented_before_exit` now means loss in cases alerted before their last fraud event; `time_to_first_alert` adds within-1h, within-24h and before-exit shares; `honest_split(immature="drop_negatives")` keeps confirmed young frauds (`honest_exclude` uses it). Audit: queue size and capacity come from all rows, a selection warning sits above the tiles, `--boot` defaults to 1000. R1 gate: precision bounds count alerted cases and accounts, not events. `fk-bench-v1` (2,000,000 events, 10 seeds, label stream with arrival times; v0 superseded). Version 0.2.0. New `scripts/creditcard_split.py` and `scripts/bench_reference.py`.


- Renamed from fraudlab to fraudkernel.

### Added

- Community files: issue forms (bug, scenario request, case request), `SECURITY.md`, `CODEOWNERS`, a pull request
  template, and drafts of five larger "help wanted" issues in `docs/help_wanted_issues.md`.
- CI on Python 3.10 to 3.13, a wheel-install job, a type check (pyright), a coverage floor of 90% on the core,
  and least-privilege `permissions:` on every workflow.
- `scripts/wheel_smoke.sh`: builds the wheel and runs the quickstart and `fraudkernel audit` from it in a fresh venv.

## [0.1.0]

### Added

- Synthetic fraud simulator with scenarios, label delay and drift.
- Baselines: hand rules, isolation forest, gradient boosting.
- Honest evaluation helpers and a score table.
- Case notebooks and a mkdocs site.
