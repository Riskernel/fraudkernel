# Leaderboard

Built by `fraudkernel leaderboard build` from the result files in `leaderboard/results/` and `research/papers/<id>/results/`. Do not edit by hand: `fraudkernel leaderboard build --check` fails when this file differs from what the result files give.

Every row was measured on generated data (the fraudkernel simulator), with labels that arrive late. There is no single combined score: the rows are sorted by dollar recall, highest first, and each scenario has its own table. Every number is the mean over the seeds shown. A dash means the metric was not measured or is not defined for that run.

- **spec**: `frozen` when the run used the benchmark's frozen scenarios, seeds and event count; `NOT the frozen spec` when it used fewer, so its numbers are not comparable with frozen rows.
- **verified**: `yes` after a maintainer re-ran the paper's full config; `no` before; `reference` for a maintainer's own reference run under `leaderboard/results/`.

## fk-bench-v2

### app_scam_mules

| # | detector | config | events | seeds | data | spec | verified | dollar recall (95% interval) | recall at budget | PR-AUC | case recall | recall at 0.1% FPR | recall at 1% FPR | drift degradation | reason-code coverage | reason-code stability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gradient_boosting | gb_pit | 2,000,000 | 0-9 | generated | frozen | reference | 0.893 [0.882, 0.905] | 0.838 | 0.679 | 0.998 | 0.648 | 0.883 | 1.054 | - | - |
| 2 | lebichot_cl | lebichot_cl | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.755 [0.629, 0.818] | 0.763 | 0.660 | 0.991 | 0.561 | 0.787 | 1.035 | - | - |
| 3 | ggbm | ggbm | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.721 [0.645, 0.839] | 0.584 | 0.483 | 0.916 | 0.456 | 0.605 | 1.062 | 1.000 | 0.994 |
| 4 | apate | apate | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.393 [0.274, 0.481] | 0.432 | 0.249 | 0.819 | 0.220 | 0.463 | 1.123 | - | - |
| 5 | tabformer | tabformer_reduced | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.186 [0.065, 0.288] | 0.259 | 0.101 | 0.837 | 0.064 | 0.274 | 1.310 | - | - |
| 6 | catchm | catchm | 100,000 | 0-2 | generated | NOT the frozen spec | no | 0.000 [0.000, 0.000] | 0.000 | 0.004 | 0.000 | 0.000 | 0.000 | - | - | - |

### ato_payout_change

| # | detector | config | events | seeds | data | spec | verified | dollar recall (95% interval) | recall at budget | PR-AUC | case recall | recall at 0.1% FPR | recall at 1% FPR | drift degradation | reason-code coverage | reason-code stability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gradient_boosting | gb_reduced | 100,000 | 0-1 | generated | NOT the frozen spec | no | 0.998 [0.997, 1.000] | 0.926 | 0.815 | 1.000 | 0.775 | 0.926 | 1.083 | - | - |
| 2 | lebichot_cl | lebichot_cl | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.976 [0.934, 1.000] | 0.847 | 0.774 | 1.000 | 0.747 | 0.862 | 1.196 | - | - |
| 3 | dbdt | dbdt_reduced | 100,000 | 0-1 | generated | NOT the frozen spec | no | 0.959 [0.922, 0.996] | 0.857 | 0.563 | 1.000 | 0.455 | 0.872 | 1.162 | - | - |
| 4 | ggbm | ggbm | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.902 [0.857, 0.964] | 0.778 | 0.678 | 0.968 | 0.729 | 0.799 | 1.133 | 1.000 | 0.998 |
| 5 | apate | apate | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.832 [0.796, 0.899] | 0.618 | 0.218 | 0.952 | 0.126 | 0.639 | 1.021 | - | - |
| 6 | gradient_boosting | gb_pit | 2,000,000 | 0-9 | generated | frozen | reference | 0.816 [0.791, 0.844] | 0.706 | 0.523 | 0.995 | 0.464 | 0.714 | 1.225 | - | - |
| 7 | tabformer | tabformer_reduced | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.785 [0.679, 0.923] | 0.629 | 0.375 | 0.952 | 0.379 | 0.653 | 1.201 | - | - |
| 8 | catchm | catchm | 100,000 | 0-2 | generated | NOT the frozen spec | no | 0.000 [0.000, 0.000] | 0.006 | 0.007 | 0.028 | 0.000 | 0.006 | - | - | - |

### cnp_card_testing

| # | detector | config | events | seeds | data | spec | verified | dollar recall (95% interval) | recall at budget | PR-AUC | case recall | recall at 0.1% FPR | recall at 1% FPR | drift degradation | reason-code coverage | reason-code stability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gradient_boosting | gb_reduced | 100,000 | 0-1 | generated | NOT the frozen spec | no | 0.858 [0.800, 0.916] | 0.663 | 0.576 | 1.000 | 0.403 | 0.748 | 1.189 | - | - |
| 2 | gradient_boosting | gb_pit | 2,000,000 | 0-9 | generated | frozen | reference | 0.805 [0.774, 0.829] | 0.831 | 0.832 | 0.998 | 0.645 | 0.965 | 1.114 | - | - |
| 3 | dbdt | dbdt_reduced | 100,000 | 0-1 | generated | NOT the frozen spec | no | 0.762 [0.667, 0.856] | 0.798 | 0.813 | 1.000 | 0.767 | 0.838 | 0.813 | - | - |
| 4 | ggbm | ggbm | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.652 [0.598, 0.744] | 0.610 | 0.600 | 0.889 | 0.433 | 0.789 | 1.151 | 1.000 | 0.982 |
| 5 | lebichot_cl | lebichot_cl | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.650 [0.359, 0.808] | 0.510 | 0.461 | 1.000 | 0.358 | 0.563 | 1.894 | - | - |
| 6 | apate | apate | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.554 [0.495, 0.617] | 0.523 | 0.428 | 1.000 | 0.279 | 0.583 | 0.905 | - | - |
| 7 | tabformer | tabformer_reduced | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.306 [0.247, 0.339] | 0.218 | 0.116 | 0.815 | 0.071 | 0.236 | 0.897 | - | - |
| 8 | catchm | catchm | 100,000 | 0-2 | generated | NOT the frozen spec | no | 0.018 [0.000, 0.032] | 0.014 | 0.010 | 0.333 | 0.001 | 0.014 | 0.632 | - | - |

### promo_abuse

| # | detector | config | events | seeds | data | spec | verified | dollar recall (95% interval) | recall at budget | PR-AUC | case recall | recall at 0.1% FPR | recall at 1% FPR | drift degradation | reason-code coverage | reason-code stability |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | lebichot_cl | lebichot_cl | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.492 [0.243, 0.770] | 0.426 | 0.619 | 1.000 | 0.433 | 0.629 | - | - | - |
| 2 | ggbm | ggbm | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.465 [0.299, 0.570] | 0.511 | 0.828 | 1.000 | 0.604 | 0.860 | - | 1.000 | 0.960 |
| 3 | gradient_boosting | gb_pit | 2,000,000 | 0-9 | generated | frozen | reference | 0.366 [0.308, 0.420] | 0.497 | 0.883 | 0.980 | 0.718 | 0.887 | 3.185 | - | - |
| 4 | apate | apate | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.142 [0.064, 0.197] | 0.270 | 0.403 | 1.000 | 0.170 | 0.396 | - | - | - |
| 5 | tabformer | tabformer_reduced | 200,000 | 0-2 | generated | NOT the frozen spec | no | 0.082 [0.017, 0.125] | 0.216 | 0.267 | 1.000 | 0.080 | 0.268 | - | - | - |
| 6 | catchm | catchm | 100,000 | 0-2 | generated | NOT the frozen spec | no | 0.000 [0.000, 0.000] | 0.000 | 0.013 | 0.000 | 0.000 | 0.000 | - | - | - |

### Timing, fk-bench-v2

Mean over the scenarios and seeds of each run; not ranked and not comparable across machines.

| detector | config | result file | score median (us) | score p99 (us) | fit (s) |
|---|---|---|---|---|---|
| apate | apate | research/papers/apate/results/apate.json | 3651.8 | 4312.5 | 7.1 |
| catchm | catchm | research/papers/catchm/results/catchm.json | 182.9 | 264.6 | 106.9 |
| dbdt | dbdt_reduced | research/papers/dbdt/results/dbdt_reduced.json | 510.0 | 595.0 | 9.7 |
| ggbm | ggbm | research/papers/ggbm/results/ggbm.json | 3584.0 | 4759.4 | 8.5 |
| gradient_boosting | gb_pit | leaderboard/results/gb_pit.json | 1097.3 | 2802.8 | 49.4 |
| gradient_boosting | gb_reduced | research/papers/dbdt/results/gb_reduced.json | 596.1 | 665.1 | 1.8 |
| lebichot_cl | lebichot_cl | research/papers/lebichot_cl/results/lebichot_cl.json | 494.1 | 572.3 | 23.4 |
| tabformer | tabformer_reduced | research/papers/tabformer/results/tabformer_reduced.json | 6420.8 | 8844.5 | 4.7 |
