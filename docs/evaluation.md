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
report. Nothing leaves your machine. The report covers the random-versus-time split gap, recall at a daily analyst queue,
the label-maturity curve, dollar recall, bootstrap confidence intervals and a cost-optimal threshold from `CostModel`.

```bash
fraudkernel audit scores.parquet -o report.html
```

Rolling-window and expanding-window backtests, PR-AUC and calibration live in `fraudkernel.eval`.

!!! limit "What this does not prove"
    - A good honest-split result on simulated data does not transfer to your production data. It makes the traps visible; it
      does not measure your fraud.
    - The audit uses the labels you give it. If your labels are biased by an old queue, the report inherits that bias.
    - Bootstrap intervals describe sampling noise, not distribution shift.

See the [Concepts](concepts.md) page for the six traps, and [notebook 01](notebooks/01_the_creditcard_csv_trap.ipynb) for the
protocol comparison run end to end.
