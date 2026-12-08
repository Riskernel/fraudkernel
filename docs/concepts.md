# Concepts: the six traps

A public fraud dataset gives you a table and a random split. A real fraud team lives with six things the table
hides. fraudkernel builds a world with all six, with a seed, so a result can be reproduced. Each trap below says what it
is, how it fools a backtest, and where it lives in the code.

```mermaid
flowchart LR
    E["event happens"] --> S["model scores it"]
    S --> Q{"in the analyst queue?"}
    Q -- yes --> R["analyst reviews: fast, reliable label"]
    Q -- no --> W["wait for a customer report or a chargeback"]
    W --> L["label arrives late, noisy, or never"]
    R --> L
```

## 1. Labels arrive late

A chargeback or a victim report can come weeks after the event. If you train on today's table, the training rows carry
labels that, at the time, nobody had yet. The model learns from information the real system would not have had.

- **How it fools you:** a random split puts last week's events in training with their final, matured labels.
- **In fraudkernel:** every event has `observed_label` and `label_time`. `fraudkernel.sim.labels_as_of(df, t)` returns only what was
  known at time `t`, and `fraudkernel.eval.honest_split` trains on labels that had matured by the cutoff. The
  [label-maturity curve](evaluation.md#label-maturity) shows how many labels are still missing at each age.

## 2. Labels are noisy

A real customer sometimes disputes a purchase they made. That is friendly fraud, and it shows up as a fraud label on a
legitimate event.

- **How it fools you:** a model can look worse (or better) than it is because the "truth" it is graded against is wrong.
- **In fraudkernel:** `friendly_fraud` marks true legitimate events that will be disputed anyway. `is_fraud` is the
  simulator's truth, kept for scoring; `observed_label` is what the team learns.

## 3. Labels are biased

Only alerts that an analyst reviews get a fast, reliable label. Everything the old system did not flag is labelled by
whatever reports trickle in.

- **How it fools you:** a new model is graded on a label set shaped by the old model's queue.
- **In fraudkernel:** `reviewed`, `review_time` and `label_source` (`review`, `report` or `none`) record the process. The
  `legacy_score` is a noisy hand-rule score that decides what the legacy queue reviews.

## 4. Fraud is organised

Mule chains, shared devices and shared payout destinations link events. Honest events are mostly not linked.

- **How it fools you:** features built from the graph can leak the answer (a ring's later members are flagged because an
  earlier member's label arrived), and a split that shuffles events across time lets a ring appear on both sides.
- **In fraudkernel:** `fraudkernel.sim.degree`, `entity_edges` and `mule_chains` expose the entity graph. Entity features in
  `fraudkernel.features` are point-in-time: they use only labels that had arrived.

## 5. Money moves on rails with different reversibility

A card payment can be disputed, an instant payment cannot be recalled, a wire sits in between. The rail changes how
late the label arrives and how much a miss costs.

- **How it fools you:** one pooled number hides that the same model is fine on one rail and useless on another.
- **In fraudkernel:** every event carries a `rail` (`card_cnp`, `instant`, `ach`, `wire`, `wallet`), and
  `fraudkernel.eval.recall_by_typology` breaks a result down by fraud type.

## 6. Teams have an alert budget and care about dollars

An analyst team can review a fixed number of alerts a day. A model that ranks fraud second after ten thousand false
positives does not help them, and a catch of a small fraud is worth less than a catch of a large one.

- **How it fools you:** AUC averages over every threshold, including ones nobody can afford to act on.
- **In fraudkernel:** `fraudkernel.eval.recall_at_budget`, `dollar_recall`, `fp_per_tp` and `fraudkernel.sim.CostModel` score a model
  at the queue size you choose and in dollars.

!!! info "Why these six"
    They are the constraints named in the [simulator design notes](design.md), chosen because each one changes a
    backtest result. The design notes list every default and say whether it is cited or illustrative.

Next: see them in [Scenarios](scenarios.md), then measure them in [Honest evaluation](evaluation.md).
