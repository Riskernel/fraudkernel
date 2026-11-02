# Honest evaluation

The naive protocol shuffles all events and splits at random. A production model is trained on the past and
scored on the future, with labels that have not matured yet. fraudlab's evaluation module:

- splits by time and respects label maturity (no training label arrives after the cutoff);
- reports recall at a fixed alert budget (for example 1%), dollar-weighted recall, false positives per
  true positive, and recall per typology;
- measures per-event scoring time with `time.perf_counter`;
- can also run the naive random-split protocol on the same data, so the gap is visible.

Numbers on this site come from run outputs in this repository. See the notebook
`notebooks/01_the_creditcard_csv_trap.ipynb`.

## Headline numbers (notebook 01)

Gradient boosting, mean of 3 seeds, 100,000 simulated events per scenario, alert budget 1% of events.
"Naive" is `random_split` (shuffle, train on final matured labels); "honest" is `honest_split`. Both score
against ground truth. Copied from the executed notebook `notebooks/01_the_creditcard_csv_trap.ipynb`.

| scenario | AUC naive | AUC honest | recall@1% naive | recall@1% honest | dollar recall honest |
|---|---|---|---|---|---|
| app_scam_mules | 0.983 | 0.989 | 0.699 | 0.754 | 0.900 |
| ato_payout_change | 0.940 | 0.945 | 0.619 | 0.777 | 0.999 |
| cnp_card_testing | 0.989 | 0.936 | 0.770 | 0.620 | 0.716 |
| promo_abuse | 0.985 | 0.978 | 0.337 | 0.536 | 0.571 |

A high AUC does not mean a high catch rate at the alert budget a team can review. In `app_scam_mules` the
honest AUC is 0.989 and fraud is 0.51% of the honest test window, so the 1% queue has room for all of it; recall
is still 0.754. In `cnp_card_testing`, the `creditcard.csv` analog, the random split reports AUC 0.989 against
0.936 on the honest split, and recall 0.770 against 0.620. The random split is not uniformly optimistic: the gap
is mixed in the other three scenarios, so we report it as measured. The point is not that it is always too
high; it is that it is not an estimate of production.

Recall at a fixed budget has a ceiling: the queue holds 1% of events, so when the test window has more fraud
than queue slots, no model can catch all of it. In `promo_abuse` the honest test window caps recall at 0.676 and
the naive one at 0.338. Naive recall (0.337) sits on its cap, so the `promo_abuse` naive-versus-honest gap
mostly measures the two caps, not the model. Notebook
01 prints the ceiling for every scenario next to the recall.
