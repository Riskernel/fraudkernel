# Good first issues

Each item is scoped to a few hours and has a clear definition of done. Adding a test is part of every item.
These entries mirror the open "good first issue" tickets; the ticket is the source of truth for status.

- **#1** Docstring example for `fraudkernel.make`: a runnable example in the docstring, run by a test.
- **#2** Parquet round-trip test for every scenario: parametrize the existing test over all four scenarios.
- **#3** CSV export dtype test: assert that timestamps and ids read back intact.
- **#4** `scripts/bench_sim.py`: print the `--seed` in the output line (the flag already exists).
- **#5** Rule baseline test: the new-device plus high-amount clause, tested on its own.
- **#6** Document the velocity threshold of `HandRules`: a docs section and a boundary test.
- **#7** IsolationForest baseline: expose `contamination` (`n_estimators` and `seed` already exist).
- **#8** Plot helper: recall-versus-alert-budget curve with matplotlib, saved as PNG.
- **#9** Plot helper: label-arrival delay histogram for chargebacks.
- **#10** Metric: precision at a fixed alert budget, tested on a hand-computed example.
- **#11** Metric: bootstrap confidence interval for recall at a 1% budget.
- **#12** Feature test: time since last event per account is point-in-time.
- **#13** Docstrings: add the 14 public names under `src/fraudkernel` that have none.
- **#14** Docs: glossary page (chargeback, friendly fraud, alert budget, label maturity, mule, ATO).
- **#15** Docs: a "reading the score table" page explaining each column.
- **#16** Type hints on the public API of `fraudkernel.eval`.
- **#17** Edge-case tests: `n_events=0` and `n_events=1` raise a clear error.
- **#18** Edge cases: a clear error for a non-integer `n_events`.
- **#19** CI: least-privilege `permissions:` block on every workflow.
- **#20** Notebook hygiene: a script that clears notebook outputs, with a test.
