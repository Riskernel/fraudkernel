# Good first issues (drafts)

Each item is scoped to a few hours and has a clear definition of done. Adding a test is part of every item.

1. **Add a `fraudlab.list_scenarios()` helper** returning the scenario names. Done: function, test, docs line.
2. **Parquet round-trip test** for every scenario (write, read, frames equal).
3. **CSV export dtype test**: reading the CSV back keeps timestamps and ids intact.
4. **Add a `--seed` flag** to `scripts/bench_sim.py` and print it in the output.
5. **Rule baseline: add a "new device plus high amount" rule** and report its recall at a 1% alert budget.
6. **Rule baseline: add a velocity rule** (events per account per hour) with a documented threshold.
7. **IsolationForest baseline: expose `n_estimators` and `contamination`** in the baseline config.
8. **Plot helper:** recall-versus-alert-budget curve with matplotlib, saved as PNG.
9. **Plot helper:** label-arrival delay histogram for chargebacks.
10. **Metric:** precision at a fixed alert budget, with test against a hand-computed example.
11. **Metric:** bootstrap confidence interval for recall at a 1% budget.
12. **Feature:** time since last event per account, with a point-in-time test.
13. **Feature:** distinct accounts per device in a trailing window, with a leakage test case.
14. **Docs:** add a glossary page (chargeback, friendly fraud, alert budget, label maturity, mule, ATO).
15. **Docs:** a "reading the score table" page explaining each column.
16. **Type hints:** add and check type hints on the public API of `fraudlab.eval`.
17. **Edge cases:** `make` with `n_events=0` and `n_events=1` returns a valid empty or one-row frame.
18. **Edge cases:** clear error message for an unknown scenario name, with a test.
19. **CI:** cache the pip install step in the GitHub Actions workflows.
20. **Notebook hygiene:** a script that clears notebook outputs for diffs, with a test.
