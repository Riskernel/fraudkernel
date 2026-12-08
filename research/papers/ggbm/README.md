# ggbm

Graph gradient boosting (Vandervorst, Deprez, Verbeke and Verdonck, 2026): gradient-boosted trees fitted on path rows of the
point-in-time entity graph, with one risk score per event.

## Method summary

Each scored event becomes a small set of paths: the event's own account alone, each first hop to a device, IP address or
counterparty it shares with the account, and a second hop to other accounts that touched that entity. A LightGBM model is
trained on one row per path, and the event score is the path-weighted sum of the model's probabilities. What is new compared
with plain gradient boosting is that the graph neighbourhood of each event enters the model through its paths.

## Inputs

The point-in-time event features (the head block, named `H:<column>`) and the entity graph as of each event, read through
`GraphIndex.accounts_at` and `entities_at`, which see only events strictly before the scored event. The detector requires
features, graph and labels.

## What it outputs

One risk score per event, higher means riskier. It is a sum of path probabilities weighted to total one per event, so it
reads as a probability-like score on the model's scale, not a calibrated probability.

## Explainability

Reason codes come from LightGBM's per-path feature contributions, weighted by path probability and averaged per event. A
reason name starts with its position: `H:` the scored event itself, `N1:` an entity one hop away, `N2:` an account two hops away.

## Deviations and ambiguities

- Path weights are uniform (1 over the number of paths of the event), and the second hop is capped per entity; both fill
  path-sampling details the paper leaves open.
- Early stopping uses the latest slice of training events by time, whole events only.
- A lone event with no graph view is scored against the training-window history.
- Explanations are our own choice, not the paper's.

The same list is in `paper.yaml` under `deviations`.

`verified: false` in `paper.yaml` stays until a maintainer re-runs the full config. The citation (title, authors, volume, year and DOI in `CITATION.bib`) was checked against the DOI record (`curl -H "Accept: application/x-bibtex" https://doi.org/10.1007/s10618-026-01249-0`); the record gives no page range.

## How to run

```bash
fraudkernel papers check ggbm          # the contract: shape, determinism, save and load, speed
PYTHONPATH=src python research/papers/ggbm/run_bench.py research/papers/ggbm/config.yaml --out research/papers/ggbm/results/ggbm.json
```

`fraudkernel bench run` finds a detector only when the `fraudkernel-papers` distribution is installed (its entry point registers ggbm), so run the config through `run_bench.py` as above. `config.yaml` is a reduced run, not the frozen spec: four scenarios, seeds 0 to 2, 200,000 events (`results/ggbm.json`).

Result files land in `results/`. `fraudkernel leaderboard build` rebuilds the board from them.
