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
