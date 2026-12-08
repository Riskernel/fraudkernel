# __ID__

Replace this line with one sentence on what the paper does and why it is on the board.

## Method summary

The paper's method in our own words: what it learns, how it scores, what is new compared with plain gradient boosting.

## Inputs

Which views the detector needs (point-in-time features, entity graph, event sequences) and which columns it reads.

## What it outputs

One risk score per event, higher means riskier. Say what the score means and whether it is a probability.

## Explainability

What explains a score: reason codes from the model, from feature contributions, or none yet.

## Deviations and ambiguities

One bullet per place this folder differs from the paper, or fills a gap the paper leaves open, with the choice made and
why. The same list is in `paper.yaml` under `deviations`.

## How to run

```bash
fraudkernel papers check __ID__          # the contract: shape, determinism, save and load, speed
fraudkernel bench run research/papers/__ID__/config.yaml
```

Result files land in `results/`. `fraudkernel leaderboard build` rebuilds the board from them.
