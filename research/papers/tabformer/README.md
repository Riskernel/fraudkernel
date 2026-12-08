# tabformer

A sequence transformer for per-account histories: every field of every row is a token, a field transformer builds a row vector,
a sequence transformer reads ten rows, and masked-field pretraining comes before a small fraud head. Based on Padhi et al.,
"Tabular Transformers for Modeling Multivariate Time Series" (ICASSP 2021, DOI 10.1109/ICASSP39728.2021.9414142, arXiv 2011.01843).
It is a plain sequence transformer, not a language model, and it is written from the method notes, never from the authors' code.

Status: `verified: false` in `paper.yaml`. The citation was checked against the DOI record and the arXiv abstract page. `verified` becomes
true only after a maintainer re-runs the full config.

## Method summary

- Each row of an account's window is cut into field tokens: amount, geo distance and session length in quantile bins, the log of the
  time gap to the previous event in quantile bins, hour of day, and the four categorical fields as their own vocabularies.
- A field transformer (one pre-norm layer, mean pooled) turns the tokens of one row into a row vector. A sequence transformer (one
  pre-norm layer, learned row positions, padded rows masked out of attention) turns ten row vectors into ten sequence vectors.
- Pretraining hides 15% of the cells with a mask token and predicts them back with cross entropy. No label is read.
- The encoder is then frozen. An MLP head reads the scored row's sequence vector joined with the window mean and gives a logit.
  Fraud rows are up-sampled so the two classes are balanced in each head epoch.

## Inputs

Needs the sequence view (`Requirements(sequences=True)`) and labels at fit time; it does not read the point-in-time feature table.
Columns read: amount, geo_km, session_sec, event_time, account_id, event_type, rail, counterparty_type, category. Install the
`papers-torch` extra for PyTorch (CPU is enough).

## What it outputs

One score per event: the head's logit (higher means riskier). It is not a calibrated probability. A scored event's window holds
only earlier events of the same account (strictly before it) plus the event itself, so nothing from the future enters a score.

## Explainability

None. The paper gives no per-event reasons and this folder adds none.

## Deviations and ambiguities

The paper leaves many choices open and gives no hyperparameters. The same list is in `paper.yaml` under `deviations`.

- Hyperparameters are not in the paper (layers, widths, heads, rates, epochs, bins). Our choices: model width 32, 2 heads, one layer in each transformer, 8 quantile bins per continuous field, AdamW at 2e-3 for pretraining, Adam at 3e-3 for the head. They are constructor parameters.
- Quantisation is unspecified in the paper. Here: per-field quantile bins fitted on the training rows (amount, geo_km, session_sec, and the log of the gap to the previous event), hour of day as 24 tokens, and the schema's categoricals (event_type, rail, counterparty_type, category) as their own vocabularies. Missing values and unseen categories map to an unknown token. The date parts and merchant fields of the paper's credit card table do not exist in the simulator, so the field set is different (9 fields per row instead of 12: amount, geo distance, session length, the gap to the previous event, hour of day, and the four categoricals).
- How the field transformer yields a row vector is unspecified. Here: learned field-position embeddings, one pre-norm transformer stack, mean pooling over the field tokens.
- Sequence transformer: learned row-position embeddings and one pre-norm stack over the ten row vectors; padded rows are masked out of attention. A window shorter than ten (an account with little history) is left-padded.
- Windows: the paper cuts windows of ten with stride 5 for pretraining and stride 10 for fraud. Here every window ends at a scored row (the nine earlier events of the same account, from the benchmark's sequence view, plus the scored event), for both pretraining and scoring, so there is no train and serve stride mismatch. Pretraining uses a random sample of such windows (default 4,000), not all of them.
- Masking: 15% of cells are replaced by the mask token and predicted with cross entropy, as in the paper. BERT's 80/10/10 replace-or-keep rule is not used (the paper does not mention it). Padding cells are never masked. The loss is averaged over hidden cells.
- Fraud label and head input are unspecified. Here: a window is positive when its last row is fraud (the as-of-cutoff label), the head reads the last row's sequence vector joined with the mean of the window's vectors, and the score is the head's logit at the scored row. The paper's LSTM head is not built; only its MLP head is.
- Class imbalance: the paper up-samples fraud to roughly equalise the classes. Here the head's training set holds all sampled fraud rows plus legitimate rows (up to 6,000 in all, at most half fraud), and each head epoch draws fraud with replacement up to the legitimate count. The head sees only these sampled rows, not the whole training stream.
- The encoder is frozen during head training, as in the paper (no end-to-end update).
- Not reported in the paper: optimiser, learning rate, batch size, epochs, depth, dropout, hardware, the test split, the F1 threshold. The values we picked for the training settings are listed in the first bullet and are constructor parameters; hardware, the authors' test split and the F1 threshold have no counterpart here. The harness's time-ordered split replaces whatever the authors used, and the harness metrics replace F1. The paper's table of F1 scores is never quoted as a result of this folder.
- TabGPT (the generator), the Frechet distance of Section 3 and the pollution regression are not built: fraudkernel needs the representation and a fraud score only. The text and Table 2 of the paper disagree on one number (492.92 against 492.95); neither is used.
- Anomaly use of the pretraining head (a low probability for an observed cell as a risk signal) is not in the paper and not used here.
- Gap field: the paper has date and time columns; here the time gap to the previous event of the account (log of seconds, quantised) and the hour of day stand in. The oldest row of a window has an unknown gap.
- Scoring without a sequence view (a one-row call, as the benchmark's timing step makes) reads a per-account buffer of the last nine training rows built once at fit and saved in weights.npz; the history index is never rebuilt per call. Scores from this path use the training-end history, not the stream's, and are used for timing only.
- Citation: title, nine authors, venue, year and pages were checked against the DOI record (doi.org content negotiation) and the arXiv abstract page; the arXiv PDF the notes were read from does not print the DOI or page range.

## How to run

```bash
fraudkernel papers check tabformer
PYTHONPATH=src python research/papers/tabformer/run_bench.py research/papers/tabformer/config.yaml \
    --out research/papers/tabformer/results/tabformer_reduced.json
```

`run_bench.py` loads the folder detector first (the papers distribution is not installed in the shared environment), then runs
`fraudkernel bench run`. Tests: `pytest tests/papers/tabformer`.

## Result

The reduced run (four scenarios, seeds 0 to 2, 200,000 events, small default network) is NOT the frozen spec (four scenarios,
seeds 0 to 9, 2,000,000 events), and its rows are not comparable with the leaderboard's full rows. Every number below is the mean over
the three seeds in `results/tabformer_reduced.json` (code at commit 285ff82, which includes the window-order fix); the per-seed values and
bootstrap intervals are in that file, and `verified` stays false until the full config is re-run.

| scenario | PR-AUC | dollar recall | recall at budget | recall at 1% false alarms |
|---|---|---|---|---|
| app_scam_mules | 0.101 | 0.186 | 0.259 | 0.274 |
| ato_payout_change | 0.375 | 0.785 | 0.629 | 0.653 |
| cnp_card_testing | 0.116 | 0.306 | 0.218 | 0.236 |
| promo_abuse | 0.267 | 0.082 | 0.216 | 0.268 |

The scores are modest everywhere except `ato_payout_change`, and the seed-to-seed spread is wide in the other three (per-seed values are in
the file's `rows`; its `summary` block has `mean`, `sd`, `lo` and `hi`, which are not the per-seed minimum and maximum). Test fraud cases
per seed are few (cnp_card_testing has 3, 1 and 9 for seeds 0, 1 and 2), so the case recall figures are coarse. The network is the small default and its settings were not changed after seeing these results.
