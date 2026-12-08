# Conformal risk control and multi-action policy optimization

Raw model scores order events from low to high risk, but production fraud operations need two extra guarantees:

1. **Calibrated probabilities corrected for label delay** (`MaturityCalibrator`).
2. **Distribution-free false-positive caps and dollar-optimal multi-tier thresholds** (`ConformalRiskController` and `optimize_policy_thresholds`).

All routines serialize to plain JSON or YAML (never pickle) and stay deterministic for a given input and seed.

## Label-maturity calibration (`MaturityCalibrator`)

When you calibrate a detector on recent history whose chargebacks or scam reports have not finished arriving, the observed fraud rate understates eventual fraud risk by the label-arrival share $m \in (0, 1]$.

`estimate_maturity_share` estimates $m$ directly from historical label arrival delays up to a cutoff. `MaturityCalibrator` fits either isotonic regression (`method="isotonic"`) or Platt logistic scaling (`method="platt"`) on observed labels and rescales probabilities by $\operatorname{clip}(\hat{p}_{\text{obs}} / m,\, 0,\, 1)$:

```python
from fraudkernel.eval import MaturityCalibrator

cal = MaturityCalibrator(method="isotonic").fit(
    cal_scores,
    cal_observed_y,
    event_time=cal_df["event_time"],
    label_time=cal_df["label_time"],
    cutoff=split_cutoff,
)
probs = cal.predict_proba(test_scores)
cal.save("calibrator.json")  # plain JSON only
```

## Split and Mondrian conformal triage (`ConformalRiskController`)

`ConformalRiskController` calibrates on a held-out set of legitimate (and optional fraud) scores to emit exact finite-sample conformal p-values and four-action triage decisions (`approve`, `step_up`, `review`, `decline`). For exchangeable legitimate traffic, each tier's false-positive rate is capped by its `alpha_*` budget.

Passing `groups` (for example, payment rail or currency tier) turns on **Mondrian** group-conditional calibration: any group with at least `min_group_size` legitimate calibration rows receives its own conformal quantile, while sparse or unseen groups fall back cleanly to the global calibration distribution.

```python
from fraudkernel.eval import ConformalRiskController

ctrl = ConformalRiskController(
    alpha_decline=0.001,
    alpha_review=0.01,
    alpha_step_up=0.05,
    min_group_size=50,
).fit(cal_scores, cal_y, groups=cal_df["rail"])

actions = ctrl.triage(test_scores, groups=test_df["rail"])
sets = ctrl.prediction_sets(test_scores, groups=test_df["rail"])
```

## Exact 4-action policy optimizer (`optimize_policy_thresholds`)

Binary alert thresholds ignore the economics of step-up authentication (3DS/MFA), manual review queues, and hard declines. `optimize_policy_thresholds` solves the four-band threshold problem (`t_step_up <= t_review <= t_decline`) exactly in $O(n \log n)$ time using prefix sums and a monotonic-deque inner search, subject to an optional daily analyst review capacity (`capacity_per_day`) and hard-decline false-positive cap (`max_decline_fpr`).

The result exports directly as a validated `PolicyBundle` YAML file that `fraudkernel.policy.load_policy` and `fraudkernel serve --policy` load without modification:

```python
from fraudkernel.policy import MultiActionCostModel, optimize_policy_thresholds

cost = MultiActionCostModel(
    step_up_cost_usd=0.25,
    step_up_abandon_rate=0.05,
    step_up_catch_rate=0.65,
    review_cost_usd=5.0,
    review_catch_rate=0.90,
    decline_friction_usd=8.0,
    decline_catch_rate=1.0,
)
opt = optimize_policy_thresholds(
    scores,
    y_true,
    amounts,
    cost=cost,
    capacity_per_day=200,
    days=30.0,
    max_decline_fpr=0.001,
    version="policy-v1",
)
yaml_text = opt.to_yaml()
```

## Drift, segment slices and paired comparisons

`fraudkernel.eval` also provides deterministic monitoring and model-comparison helpers surfaced inside `fraudkernel audit`:

- `score_drift_psi(ref, cur)` and `score_drift_ks(ref, cur)` for distribution shift between reference and recent windows.
- `slice_metrics(...)` and `slice_disparity(...)` for per-segment recall, dollar recall, and false-positive rate gaps (`--slice COL`).
- `compare_scores_paired(y, score_a, score_b, ...)` for paired bootstrap confidence intervals when evaluating a challenger model against a champion (`--compare-score COL`).
