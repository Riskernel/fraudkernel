# catchm

CATCHM (Van Belle, Baesens and De Weerdt, Decision Support Systems, 2023) scores a card transaction from the shape of the payment graph: who paid which merchant. It is on the board as the graph-embedding entry; nothing is hand-built from the network.

## Method summary

Training builds a graph of three node types: accounts, counterparties (the paper's cardholders and merchants) and transactions. Each transaction is linked to its account and its counterparty. One artificial fraud node is linked to every training transaction whose label had arrived by the cutoff, which pulls fraud transactions together in the embedding space. DeepWalk (random walks over the graph, read as sentences, and trained as a skip-gram language model) gives every node a vector, and a gradient-boosted tree model is trained on the transaction vectors.

A new transaction was never in the graph, so it gets a vector by pooling (the paper's Algorithm 1): the vector of the latest training transaction shared by its account and counterparty, else the mean vector of the account's training transactions, else the mean vector of the counterparty's, else the mean of the graph. The graph and the vectors do not change while scoring, and the pooling tables are built once at fit (or load), so a score is a few sorted-key lookups plus one boosting prediction. The paper's optional second model on recency, frequency and monetary features, stacked by logistic regression, is not built.

## Inputs

Graph ids only: `account_id`, `counterparty_id`, `event_time`, and the as-of-cutoff labels of the training events. It reads no feature table (`Requirements(features=False)`) and builds its own tables from the training view.

## What it outputs

One probability per event from the boosting head, higher means riskier. The probability is not calibrated to the simulator's real fraud rate beyond what the head learns. With a single-class training set every score is 0.

## Explainability

None yet. The head reads opaque embedding dimensions. The detector keeps one piece of provenance: `Detector.case_shares(view)` reports how many rows each Algorithm 1 case embedded, which shows when rows have an account and a counterparty that were both unseen in training, so the method falls back to one constant vector.

## Result: at chance on these worlds

The shipped run does not beat chance. A random score has a PR-AUC about equal to the fraud rate, and that is what this run has (means over seeds 0 to 2, from `results/catchm.json`):

| scenario | test fraud rate | PR-AUC | dollar recall | recall at budget |
|---|---|---|---|---|
| cnp_card_testing | 0.0071 | 0.0103 | 0.018 | 0.014 |
| app_scam_mules | 0.0044 | 0.0041 | 0.000 | 0.000 |
| ato_payout_change | 0.0068 | 0.0073 | 0.000 | 0.006 |
| promo_abuse | 0.0130 | 0.0126 | 0.000 | 0.000 |

Single seeds move around: `cnp_card_testing` seed 0 finds both of its two test cases, seeds 1 and 2 find none.

We found no bug behind this. On a planted world where only the network separates fraud, the same code at the same setting scores far above chance, also on the rows that get only an account mean (`tests/papers/catchm/test_catchm.py`). The test collapses when vectors are shuffled between rows. Two things likely explain the result. First, every training fraud is linked to the fraud node, so the head sees vectors that already carry the label, while a test row gets a pooled vector of past transactions. That helps only if the new fraud sits on accounts or account and counterparty pairs that had fraud before, and in these worlds it mostly does not. Second, the DeepWalk is reduced; the paper's setting was not run, so its part is not ruled out. `python research/papers/catchm/diagnose.py` measures this on the benchmark worlds and writes `diagnostics.json`: the share and AUC of each Algorithm 1 case (the constant fallback is the `graph_mean` case), overlap with past fraud, and the same pipeline with a matrix-factorisation embedding in place of ours.

The committed `diagnostics.json` is one run of that script (seed 0, 100,000 events per world, the benchmark setting, plus one near-paper setting; it is an analysis run, not a benchmark record). Its seed 0 PR-AUC values equal those in `results/catchm.json`. What it shows:

- The head fits its own training vectors almost perfectly (AUC 0.996 to 1.0) and scores 0.46 to 0.58 AUC on the test rows, so what it learns does not carry over.
- Share of test fraud rows whose account had fraud in training: 3.9% in `cnp_card_testing`, 0% in the other three scenarios (legit rows: 6.8%, 3.0%, 1.8%, 0%). New fraud mostly lands on accounts with no earlier fraud, which is what the label-linked vectors would need.
- Most fraud rows get the pooled account mean (187 of 230 in `cnp_card_testing`, 68 of 69 in `app_scam_mules`, 44 of 44 in `ato_payout_change`); in `promo_abuse` 152 of 242 get the constant fallback.
- A matrix-factorisation embedding in place of DeepWalk gives AUC 0.46 to 0.62 on the same worlds, also close to chance.
- A near-paper setting (5 walks, length 40, dimension 64, window 5; 924 seconds to fit) on `ato_payout_change` gives AUC 0.592 against 0.577 at the benchmark setting, with PR-AUC 0.0028 against 0.0034. The paper's full setting (10 walks, length 80, dimension 128) and the other three scenarios were not run at that scale.

## Deviations and ambiguities

- LightGBM replaces XGBoost (same family; the winning cell of the paper's grid is not reported). A fixed small setting with early stopping on a validation split replaces the Table 1 grid search (the benchmark caps the trees at 200, the grid has 100 and 300; columns are sampled per tree and per node, the paper per tree and per level).
- The DeepWalk is our numpy skip-gram with negative sampling (3 negatives in the benchmark run, 5 as the default of `deepwalk()`; noise at degree^0.75, one pass, decaying rate, batched updates with square-root hub damping). The paper gives no skip-gram flavour, epochs, learning rate or library.
- Paper settings (10 walks, length 80, dim 128, window 5) are the defaults of `deepwalk()` and `Detector.paper_params()`. The detector defaults are smaller (2, 16, 16, 2) for the 60 second contract check, and `config.yaml` states the benchmark setting (3, 20, 32, 3). The paper's setting was not run on the benchmark worlds: it trains on many more walk pairs per node than the reduced setting. Fit seconds of the reduced setting are in the `timing` block of `results/catchm.json`.
- Validation uses the inductive path: stage 1 builds the graph from the first 80% of training events by time and embeds the last 20% by pooling, the way test rows are embedded; early stopping and the F1 threshold (kept in the detector state, not used for scoring) come from that split. The paper takes 20% of the training data for validation and does not say those rows leave the graph; keeping them in would make validation optimistic. Embedding them by pooling is our choice, not the paper's procedure. Stage 2 rebuilds the graph on all training events and refits the head for the stage 1 round count.
- Algorithm 1 is read as four branches (the prose lists five). The graph-mean fallback averages transaction nodes; `unseen_mean="all_nodes"` averages every node, as the pseudocode literally reads.
- The cardholder is the account and the merchant is the event's counterparty of any type (merchant, account, payout method, promo, external). An event without a counterparty gets no counterparty edge.
- The graph is frozen at fit: scored events are not added to it, and a score never reads another row of the batch.
- Labels: only labels that had arrived by the cutoff (`label_as_of`) link to the fraud node. The paper does not discuss label delay.
- Window: the benchmark trains on every training row of a world and scores a later stretch with no retraining. The paper trains on 1, 2 or 4 days and scores the next single day.
- Data: the paper's private card data is not used. In the simulator, accounts repeat unevenly across worlds, so the share of rows that fall back to the constant vector differs by world (check `case_shares`). No number here compares with the paper's AUCPR or F1.
- Citation: title, authors, volume, pages and year were checked against the DOI record (`curl -H "Accept: application/x-bibtex" https://doi.org/10.1016/j.dss.2022.113866`). The DOI record gives year 2023 (January); the blinded preprint the notes were read from is dated 2022.

## How to run

```bash
fraudkernel papers check catchm          # the contract: shape, determinism, save and load, speed
python research/papers/catchm/run_bench.py   # fraudkernel bench run on config.yaml, written to results/catchm.json
```

`run_bench.py` loads this folder's detector the way `papers check` does, so nothing needs installing. The shipped result is **not the frozen spec**: 100,000 events per world (spec 2,000,000), seeds 0 to 2 (spec 0 to 9), four scenarios, and the reduced DeepWalk above. `fraudkernel leaderboard build` rebuilds the board from `results/`.
