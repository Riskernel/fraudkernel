# Benchmark task: fk-bench-v0

A frozen, versioned task so two people can report the same number for the same model. There is no leaderboard.

| part | fixed value |
|---|---|
| scenarios | `cnp_card_testing`, `app_scam_mules`, `ato_payout_change`, `promo_abuse` |
| seeds | 0 to 4 |
| events per world | 100,000 |
| split | cutoff at the 60% time quantile; train on the past, test on a seeded random half of the final period |
| label view | labels as known at the cutoff, unarrived labels look legitimate (`honest_time`) |
| alert budget | 1% of test rows |
| metrics | recall at the budget, dollar recall on `loss_usd`, PR-AUC, case recall, each with a 95% bootstrap interval that resamples whole fraud cases and accounts |

```python
from fraudkernel import bench

task = bench.load("cnp_card_testing", seed=0)  # task.train has observable columns and label_as_of; task.test has no truth
scores = my_model(task.train, task.test)  # one score per test row, higher = riskier
print(bench.score("cnp_card_testing", 0, scores))
```

`train` and `test` hold only observable columns. Scoring regenerates the world from the seed, so the answer key never ships with
the task. Any change to the spec changes the version string. `bench.spec()` returns the spec.
