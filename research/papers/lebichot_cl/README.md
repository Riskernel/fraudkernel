# lebichot_cl

Lebichot et al. (2024) study how a card-fraud model forgets older fraud patterns when it keeps learning on new days. They
compare 13 update strategies and propose the plasticity and stability matrix; this folder implements five of the 13 and the
matrix. It is on the board because it is the paper our drift evaluation follows.

## Method summary

A small dense network (64 and 32 hidden units) is trained on the first 61 days of the stream. The detector then replays
the rest of the training window day by day with a 7-day label delay: on day t it trains on day t - 7 only. The labels come
from one vector, the labels as of the training cutoff, with labels that had not arrived by then counted as legitimate. They
are not re-cut for each replay day, so a label that arrived after day t but before the cutoff is used on day t. The paper's
setting is an idealised 7-day delay, and so is this replay (see Deviations). Five strategies are available through the
`strategy` parameter:

- `batch`: train once on the initial days and never update.
- `retrain`: retrain from scratch on the most recent labelled days, as many as the initial set (the last 61 days).
- `finetune`: keep updating every layer on each new day.
- `frz`: train all layers on the initial days, then update only the last layer.
- `frze`: an ensemble of `n_members` frozen-body networks with different seeds, probabilities averaged. This is the
  authors' pick (they chose it for the best trade-off of accuracy and stability, not the best accuracy) and the default.

What is new compared with plain gradient boosting: the detector is a neural network whose update rule is the object of
study, and `drift.py` builds the plasticity and stability matrix over a test window and the regret measure (the paper's
Eq. 5) from it.

## Inputs

The point-in-time feature view (`features=True`) with labels. The detector reads the numeric columns of that view and
no entity graph or event sequence.

## What it outputs

One score per event, higher means riskier. The score is the mean sigmoid output of the network members, so it lies in
(0, 1) and is read as an estimated fraud probability, not a calibrated one.

## Explainability

None yet. The network gives no reason codes, and the config reports reason-code coverage only as a measured column.

## Deviations and ambiguities

- Network size 64 and 32 hidden units is our choice; the paper does not give the architecture.
- The positive class weight of 20 in the loss is our choice; the paper states no weighting.
- Features pass through a signed log transform before the network, for stability on heavy-tailed amounts.
- The ensemble averages member probabilities. The paper does not state its combination rule.
- Ensemble size 10 comes from the paper's Table 1.
- The replay inside `fit` uses the one label vector as of the training cutoff (unarrived labels count as legitimate), not the
  labels observable on each replay day. The drift replay in `run_drift.py` uses the final label of day t - 7 whatever date it
  arrived in the simulated world. Both are the paper's idealised 7-day delay, not an observable-label replay;
  `run_drift.py` prints the share of fraud labels this uses before they arrived and `DRIFT.md` records it.
- The cutoff falls inside a day, so the first replayed test day can be served by a model whose delay is not exactly 7 days.
- Regret is undefined where the reference accuracy is 0, so each strategy's regret mean covers a different set of cells
  (`regret_cells`); compare the means with that in mind.
- Adam, 6 epochs on the initial days and 5 per update, learning rates 2e-3 and 1e-3, and batch sizes 512 and 64 are our choices;
  the paper states none of them.
- `score()` cannot absorb test-window labels, so the drift replay lives in `drift.py`.
- Pr@k is per transaction. The paper's "card-based" Pr@100 is never defined in its text.
- Of the paper's 13 strategies, IncrE, ExpR, GenR, GenRE, NCE, EWC, IMM and IMME are not implemented here, and neither is the
  Friedman and Nemenyi comparison. Implemented: Batch, Retr, Incr, Frz and FrzE.
- Loading a saved detector and scoring needs only numpy and scipy; `update` and `fit` need torch (the `papers-torch` extra).
  For `retrain`, the buffer of recent labelled days is saved with the weights so `update` after a load matches the in-memory detector.
- The benchmark run is NOT the frozen spec: 200,000 events per world (the spec is 2,000,000) and seeds 0 to 2 (the spec is
  0 to 9). The result is labelled that way in `config.yaml` and on the board.
- The authors state their code is not public and their data is confidential, with only a short anonymised public version of the
  data collection (paper, Section 6.2). Nothing here is checked against the authors' code.

`verified: false` in `paper.yaml` stays until a maintainer re-runs the full config. The citation (title, authors, volume, pages, and year in `CITATION.bib`) was checked against the DOI record (`curl -H "Accept: application/x-bibtex" https://doi.org/10.1016/j.eswa.2024.123445`).

## How to run

```bash
fraudkernel papers check lebichot_cl          # the contract: shape, determinism, save and load, speed
fraudkernel bench run research/papers/lebichot_cl/config.yaml
python research/papers/lebichot_cl/run_drift.py --out research/papers/lebichot_cl/DRIFT.md
```

Result files land in `results/`. `fraudkernel leaderboard build` rebuilds the board from them. The drift summary is
written outside `results/` on purpose: the leaderboard reads every JSON file there as a result record.
