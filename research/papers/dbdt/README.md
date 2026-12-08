# dbdt

Deep Boosting Decision Trees (Xu, Wang, Liao and Wang, *Decision Support Systems* 2023): a supervised fraud scorer that joins soft
decision trees with small neural networks at their splits and trains the whole ensemble jointly, with a loss aimed at AUC for rare
fraud. It is on the board as the "deep soft-tree boosting" entry among the tabular detectors.

## Method summary

- **Soft tree.** A binary tree of depth d has 2^d - 1 inner nodes and 2^d leaves. Each inner node is a small network (one hidden
  layer) that reads the whole feature vector and outputs the probability of going right. Every row reaches every leaf with a path
  probability (the product of the gates along the path), and the tree outputs the leaf values weighted by those probabilities.
- **Boosting.** The ensemble score is the sum of the tree outputs. Tree t is fitted to the residual of the exponential loss left
  by trees 1 to t-1, y * exp(-y * H), but all trees are trained together by one optimiser step per batch, not one after another as
  in classic gradient boosting.
- **Two regularisers.** One keeps every node from sending all rows the same way (a balance term on the average gate), one is a
  squared-weight penalty.
- **Imbalance handling (the paper's DBDT-Com).** The squared AUC loss is rewritten as a min-max problem with two scalars and one
  dual variable, and evaluated after one gradient step on the average exponential loss, so the features are shaped by the easy loss
  and the classifier by the AUC loss. A moving average, momentum, adaptive step sizes and the second-order term of the inner step are
  used (see `_train_compositional`). `mode="sgd"` skips the AUC part and gives the paper's DBDT-SGD.
- Compared with plain gradient boosting: the splits are learned soft projections rather than single-feature thresholds, the trees
  share one optimiser, and the objective can target ranking.

## Inputs

The point-in-time feature table (`Requirements(features=True, labels=True)`): every numeric column, median-filled and
standard-scaled (signed log1p first for very wide columns), plus the labels known at the cutoff. No graph, no sequences.

## What it outputs

One real score per event, higher is riskier. It is the sum of the tree outputs: a ranking value, not a probability, and it is
not calibrated. The AUC loss only constrains the order of scores.

## Explainability

None yet. The method has no per-event reasons; the paper's only explanation is global permutation importance, which is not
implemented here. A soft tree with network gates is not readable as rules, so we do not call it interpretable.

## Deviations and ambiguities

The paper leaves several settings open and is loose about a few definitions. Each choice is a line in `paper.yaml` under
`deviations`; the short version:

- Depth counts decision levels (2^d - 1 inner nodes). Path probability is a product (the printed sum is a typo). Routing is soft
  at inference.
- Residuals are constants when a tree is fitted. The exponent is clipped. The node network is one ReLU layer of width 8.
- The unbounded score is passed through a sigmoid for the AUC stage, and the dual variable is projected to [-1, 1].
- The momentum rule uses the standard Adam convention with bias correction. The inner step size, the moving-average weight and the
  learning rate are our choices because the paper does not report them.
- The regularisers act on the per-batch mean loss. Defaults are small (8 trees, depth 3, 8 epochs) against the paper's 40 trees,
  depth 4 and 200 epochs; the paper's size is reachable through the constructor but was not run.
- The paper's evaluation (10-fold random cross-validation, AUC) is replaced by the harness's time-ordered split and metrics. The
  paper's reported AUCs are the paper's, never results of this folder.

`verified: false` in `paper.yaml` means no maintainer has re-run the full config yet. The citation (title, authors, venue, year, volume, pages and DOI in `CITATION.bib`) was checked against the DOI record (`curl -H "Accept: application/x-bibtex" https://doi.org/10.1016/j.dss.2023.114037`). The benchmark config below was not run at full size.

## How to run

```bash
pip install "fraudkernel-papers[papers-torch]"                # or: pip install torch  (CPU build is enough)
fraudkernel papers check dbdt                                 # the contract: shape, determinism, save and load, speed
fraudkernel bench run research/papers/dbdt/config.yaml        # needs the detector registered, see below
```

`bench run` looks the detector up by name, so `dbdt` must be registered: either install the `fraudkernel-papers` distribution
(its entry point does it) or use `run_bench.py`, which imports `detector.py` from this folder first:
`PYTHONPATH=src python research/papers/dbdt/run_bench.py research/papers/dbdt/config.yaml --out research/papers/dbdt/results/dbdt_reduced.json`.

`config.yaml` is a reduced run (**not the frozen spec**): two scenarios, two seeds, 100,000 events. The frozen fk-bench-v2 spec
is four scenarios, ten seeds and 2,000,000 events; a CPU run of that size for this detector was not attempted. Result files land
in `results/`, and `fraudkernel leaderboard build` marks a result that is not the frozen spec.

Weights are saved as `weights.npz` (plain arrays, no pickle) next to `detector.json`.

## Reduced result

`results/dbdt_reduced.json` (run output, 2 scenarios x 2 seeds, 100,000 events, default network; **not the frozen spec**).
Mean over the two seeds. `results/gb_reduced.json` is the same config with the `gradient_boosting` baseline, for comparison only. Its baseline config file is not in the repo, so that run cannot be repeated from a file.

| scenario | metric | dbdt | gradient_boosting |
|---|---|---|---|
| cnp_card_testing | pr_auc | 0.813 | 0.576 |
| cnp_card_testing | recall_at_budget | 0.798 | 0.663 |
| cnp_card_testing | dollar_recall | 0.762 | 0.858 |
| ato_payout_change | pr_auc | 0.563 | 0.815 |
| ato_payout_change | recall_at_budget | 0.857 | 0.926 |
| ato_payout_change | dollar_recall | 0.959 | 0.998 |

The defaults were not tuned after this run. On the account-takeover scenario this detector is below the baseline on PR AUC and recall at budget, and on card testing it is below on dollar recall, and the
text says so; the detector is not the paper's full-size configuration (see Deviations).
