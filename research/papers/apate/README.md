# apate

Van Vlasselaer et al. (2015), "APATE: A novel approach for automated credit card transaction fraud detection using
network-based extensions", Decision Support Systems 75 (2015) 38-48. It is on the board as a graph-paradigm baseline. It is
built from the paper's text alone, because the paper links no code.

## Method summary

APATE adds network evidence to plain transaction features. Three parts:

1. Intrinsic RFM counts. For each transaction: the number, total amount and recency of the account's earlier transactions over
   1 hour, 1 day and 1 week, at four levels (the account overall, the counterparty, the category and the rail). Only earlier
   rows count; at scoring time they are every earlier event of the whole observable stream, not only the rows scored together.
2. Network exposure. Each daily snapshot runs a time-decayed personalised PageRank over the graph of accounts, counterparties
   and transactions. Seeds are fraud transactions whose labels are assumed to have arrived (event time plus the label lag, A6).
   Three decay windows (1, 7 and 30 days) can each give three scores per transaction: card level (CCH), counterparty level (MC)
   and repeat pair (TX). Only a window longer than the label lag can hold a seed, so only those windows are features (A3). With
   the default lag of 7 days that is the 30-day window alone, three network scores.
3. Head. A LightGBM classifier on the RFM and exposure features plus three category-risk buckets, trained on daily snapshots
   of the training pool. This head replaces the paper's comparison of forests, logistic regression and a perceptron (E3).

The paper's method is what is new here compared with plain gradient boosting: the network scores are built from the graph of
earlier fraud, not from the row alone.

## Inputs

Reads account_id, counterparty_id and counterparty_type, event_time, amount, category, rail, geo_km and the training labels.
It declares no point-in-time feature matrix (features=False, labels=True), so any X it is given is ignored. It declares
graph=True: at scoring time the graph view gives it the whole observable stream (no truth or label columns), and a row's RFM
counts read only events strictly earlier than that row, so a score does not depend on which other rows are scored with it and
does not change when later events are appended. Without a graph view (the runner's one-row latency path, `score_one`) a batch
sees only the stored history and its own rows; `score_median_us` in a result file therefore times that no-graph fallback,
not the path the benchmark scores use.

## What it outputs

One finite score per row, higher is riskier. It is the head's predicted fraud probability, not a calibrated probability.

## Explainability

None yet. The paper gives no per-transaction explanation, and this folder does not add one.

## Deviations and ambiguities

The same list, with the reasons, is in `paper.yaml` under `deviations`.

- A1: decay gamma = ln(100)/W per window, so the weight is 1 percent at the window edge. The paper's printed values are
  ambiguous; they stay available as `gamma_mode="paper"`.
- A2: the paper's "alpha" values are its gamma values (a typo); alpha is 0.85.
- A3: the paper's feature counts disagree; this folder uses 48 RFM variables, 5 amount and geo variables, 3 risk buckets and up
  to 9 network scores (3 per live window; 3 with the default lag, because the 1-day and 7-day windows are not longer than the
  7-day lag and are dropped). How many rows have a non-zero 30-day column depends on the scenario; the detector exposes it as
  `network_live_share`, and it is not recorded in the result files.
- A4: RFM windows are 1 hour, 1 day and 1 week; network windows are configured as 1, 7 and 30 days, of which only those longer
  than the label lag are features.
- A5: frequency is a count and monetary value a total within the window; recency is capped at the window length.
- A6: `label_time` is not in the view, so a fraud label counts as known at event time plus `label_lag_days`. A window no longer
  than the lag can hold no seed, so its three columns would be zero on every row: those windows are dropped (the constructor
  raises if no window is left).
- A7: PageRank stops after 50 iterations or an L1 change below 1e-6, and starts from the normalised z vector (not random).
- A8: a repeat card-counterparty pair takes the score of its most recent transaction in the snapshot; otherwise the paper's
  blend of the two node scores.
- A9: category-risk buckets are terciles of the training fraud rate per category; with fewer than three categories all are mid.
  Each training row's bucket uses the fraud rate computed with that row's own label (a mild target encoding on the training
  side).
- A10: the paper's "specificity" column is read as recall of the fraud class. No metric is computed here.
- A11: the paper gives a month and five weeks; we follow the five weeks.
- A12: training rows use daily snapshots built from earlier events only, so a row never sees its own label. The view has no
  `label_time`, so a label counts as known at event time plus the lag (A6). Where real labels arrive later than that, a training
  snapshot can be seeded from labels that had not yet arrived: a mismatch between training and scoring, not test leakage. Test
  rows use one frozen snapshot at the cutoff, seeded by the same rule as training.
- E1: the paper's merchant node is the event's counterparty node of any type. Events with no counterparty get account-only RFM
  and card-level exposure only.
- E2: country, currency and region levels are dropped, because the views have no such fields.
- E3: LightGBM with 2-to-1 negative subsampling replaces the paper's forest, logistic and perceptron comparison.
- E4: no refresh after the cutoff. The harness gives no labels after it, so the frozen snapshot is not updated.
- E5: `label_lag_days = 7` is assumed; the paper does not state the delay before a fraud label is confirmed. The simulator's
  real label delays differ by scenario and are often longer, which is the mismatch described in A12.

## How to run

```bash
fraudkernel papers check apate                       # the contract: shape, determinism, save and load, speed
python research/papers/apate/run_bench.py            # the bench config: 200,000 events, seeds 0 to 2 (not the frozen spec)
```

Result files land in `results/`. `fraudkernel leaderboard build` rebuilds the board from them.
