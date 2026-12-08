# Honest evaluation

The naive protocol shuffles all events and splits at random. A production model is trained on the past and scored on the
future, with labels that have not matured yet. This page says what fraudkernel measures instead, and why each choice is
there. Headline numbers are not typed on this page: they come from the results file that also feeds the README, so there
is one source.

```mermaid
flowchart TB
    subgraph naive["random split"]
      direction LR
      N1["shuffle all events"] --> N2["train on final, matured labels"] --> N3["score on rows from the same weeks"]
    end
    subgraph honest["honest split"]
      direction LR
      H1["pick a cutoff time"] --> H2["train on events before it,<br/>with labels that had arrived by it"] --> H3["score on the events after it"]
    end
```

## The two protocols

- `fraudkernel.eval.random_split` is the usual recipe: shuffle, train, score. It trains on final labels, including
  chargebacks that had not arrived at the time.
- `fraudkernel.eval.honest_split` splits by time and respects label maturity: no training label arrives after the cutoff.
- `fraudkernel.eval.compare_protocols` runs both on the same data so the gap is visible.

Both score against ground truth (`is_fraud`), never against the delayed labels, so a model is not rewarded for matching a
late or noisy label.

!!! warning "What the random split is, and is not"
    `random_split` is not a reproduction of how anyone scores `creditcard.csv`. It is the same recipe applied to a world
    where time and label delay exist. The point is the size of the gap, which depends on the scenario.

## What gets reported

| metric | function | why it is there |
|---|---|---|
| recall at a fixed alert budget | `recall_at_budget` | a team reviews a fixed number of alerts a day |
| dollar-weighted recall | `dollar_recall` | a large fraud is worth more than a small one |
| false positives per true positive | `fp_per_tp` | analyst effort per catch |
| recall by fraud type | `recall_by_typology` | one pooled number hides a type the model misses |
| AUC | `auc` | reported, but never alone: it averages over thresholds nobody can afford |
| scoring time per event | `per_event_scoring_time` | measured with `time.perf_counter` |
| cost at a threshold | `fraudkernel.sim.CostModel` | missed fraud, review cost and friction in dollars |

## Label maturity

A label that is missing is not a legitimate event. At a given age after an event, some fraud has been reported and some
has not. The label-maturity curve plots the share of eventual labels that had arrived against event age, so you can see
how long a backtest window must wait before its recent weeks mean anything. It is one of the panels of `fraudkernel audit`.

## Audit your own scores

`fraudkernel audit` takes a Parquet or CSV of your own scores, labels, event times and label times, and writes a local HTML
report. Nothing leaves your machine. The report covers whole-period versus latest-period drift (same scores, nothing retrained), recall at a daily analyst queue,
the label-maturity curve, dollar recall, bootstrap confidence intervals and a cost-optimal threshold from `CostModel`.

```bash
fraudkernel audit scores.parquet -o report.html
```

Rolling-window and expanding-window backtests, PR-AUC and calibration live in `fraudkernel.eval`.

## Same test rows, five training protocols

The question is what training was allowed to see, so every protocol is scored on the **same** final-period test rows
(`fraudkernel.eval.same_test_splits`, `compare_protocols`): `honest_time` (the past, labels as known at the cutoff),
`honest_exclude` (also drops the whole immature window, every row younger than `maturity_days=30` before the cutoff, `immature="exclude"`; dropping only the young negatives while keeping the young confirmed frauds would make the last 30 days of training 100% fraud, a time leak, so `immature="drop_negatives"` is now only an alias of `"exclude"`), `matured_labels` (same rows, final
labels), `oracle` (same rows, ground truth) and `naive_random` (a random sample of all other rows, future included, final
labels). Differences isolate label delay, label noise and the `creditcard.csv` habit. The older comparison scored a random 30%
of all weeks against the last 40% of time, which are different rows with different prevalence; it is kept as `legacy_*` in
`results/results.json` and is not the headline. Headline numbers are means over 10 seeds with the sd and a seed-paired 95%
interval; the interval resamples worlds, and `bootstrap_ci(..., cluster=...)` resamples whole cases or days inside one world.
The number of fraud cases per test window is in the case table of the [results page](results.md) (`test_cases` in `results/results.json`), and the spread across seeds is wide.

The same random-versus-time comparison on the real ULB `creditcard.csv` is [results/creditcard_split.json](https://github.com/Riskernel/fraudkernel/blob/main/results/creditcard_split.json), written by `scripts/creditcard_split.py`. That file has final labels over two days, so it tests neither label delay nor drift, and its two splits test on different rows.

## Money and cases

`dollar_recall` weighs by `loss_usd` (the victim payment once) when that column exists, not by every mule hop's amount, which
re-counts the same money. `case_recall`, `time_to_first_alert` and `dollars_prevented_before_exit` (`fraudkernel.eval`) score what
a fraud team is judged on: cases touched, hours from the first fraud event to the first alert, and the share of loss that
happens after the first alert.

## References

- Dal Pozzolo, Boracchi, Caelen, Alippi and Bontempi, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning
  Strategy", IEEE Transactions on Neural Networks and Learning Systems 29(8), 2018: verification latency and the
  alert-feedback interaction. fraudkernel adds a runnable world with late, noisy and missing labels, same-test-rows protocol
  comparison, case-level metrics and a local audit.
- Le Borgne, Siblini, Lebichot and Bontempi, *Reproducible Machine Learning for Credit Card Fraud Detection: Practical
  Handbook* (Fraud-Detection-Handbook): time splits with a delay period and top-k precision.

## A worked example on a public dataset (Sparkov, itself simulated)

<!-- sparkov:start (generated by scripts/render_readme.py from results/sparkov/sparkov_audit.json; do not edit by hand) -->

A worked example on a public dataset (Sparkov, itself simulated, so this shows the tool, not a finding about real fraud): a gradient-boosting model trained on the first half of Sparkov's `fraudTest.csv` (simulated cards, CC0, downloaded from source, never redistributed here) and graded on the later half, 200,000 events with 946 fraud (0.47%), 2020-08-30 to 2020-11-24. Sparkov carries no label-arrival time, so the label-maturity view is omitted, and the audit found no meaningful period gap. The full report is `results/sparkov/sparkov_audit.html` (screenshot: `results/sparkov/sparkov_audit.png`); every figure below comes from `results/sparkov/sparkov_audit.json`, written by `scripts/sparkov_proof.py`.

| measure | value |
|---|---|
| recall at a 24-a-day analyst queue | 71.5% (95% CI 68.3% to 74.9%) |
| recall at a 1% alert budget, random sample of the period | 71.8% |
| recall at a 1% alert budget, latest period (same scores) | 74.1% |
| dollar recall | 79.7% (95% CI 75.9% to 83.8%) |
| PR-AUC (no-skill baseline 0.005) | 0.661 (95% CI 0.627 to 0.695) |
| ROC AUC | 0.914 (95% CI 0.892 to 0.933) |
| Brier score / expected calibration error | 0.0028 / 0.0024 |

<!-- sparkov:end -->

!!! limit "What this does not prove"
    - A good honest-split result on simulated data does not transfer to your production data. It makes the traps visible; it
      does not measure your fraud.
    - The audit uses the labels you give it. If your labels are biased by an old queue, the report inherits that bias.
    - Bootstrap intervals describe sampling noise, not distribution shift.

See the [Concepts](concepts.md) page for the six traps, and [notebook 01](notebooks/01_the_creditcard_csv_trap.ipynb) for the
protocol comparison run end to end.
