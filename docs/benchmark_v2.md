# Benchmark v2: fk-bench-v2

`fk-bench-v2` is the `fk-bench-v1` task (see [the v1 task](bench.md)) with the questions a production team asks next. It uses the same four simulated worlds, the same seeds, the same split and the same 1% alert budget, so every v1 statistic is a subset of a v2 result. A benchmark spec is frozen: change a scenario, a seed list, the event count or a metric definition and the version string changes.

The runner takes one YAML file (an experiment config), runs one detector over every scenario and seed in it, and writes one result file.

## What it measures

Every statistic is computed on the test rows of one scenario and seed. "Alert" means the row is in the review queue. "Queue" means the list of rows a team can look at.

| Metric | In plain words |
| --- | --- |
| `recall_at_budget` | The share of fraud events that land in the queue when the queue holds the top 1% of test rows by score. |
| `dollar_recall` | The same, counted in dollars: the share of fraud loss (`loss_usd`) that sits in queued rows. |
| `pr_auc` | Area under the precision-recall curve (average precision). Precision is the share of alerts that are fraud; recall is the share of fraud that is alerted. Fraud is rare, so a no-skill model scores about the fraud rate. |
| `case_recall` | The share of whole fraud cases with at least one alerted event. A case is one fraud story (many events); catching any one event counts as catching the case. |
| `recall_at_fpr_0.001`, `recall_at_fpr_0.01` | The share of fraud caught when at most 0.1% (or 1%) of the legitimate test rows may alert. Ties at the threshold never alert, so the false-positive rate cannot exceed the limit. |
| `drift_degradation` | How much recall at the budget falls as time passes, with no retraining. See below. |
| `reason_code_coverage` | The share of alerts that carry at least one reason code. |
| `reason_code_stability` | How stable the reason codes are under small input noise: the mean overlap (Jaccard similarity: shared codes divided by all codes) of each alert's top three codes before and after multiplying each numeric input by `1 + 0.01 * z`, where `z` is a seeded random draw from a standard normal distribution. |
| `score_median_us`, `score_p99_us` | The median and the 99th-percentile time, in microseconds, to score one event on its own. |

The first four are the v1 statistics and use the same code path as v1.

### Drift definition

The test rows are cut into four slices of equal time length, from the first test row to the last. Each slice gets its own queue: the top 1% of that slice's rows by score. Recall at the budget is measured in each slice. `drift_degradation` is the last slice's value divided by the first slice's value. 1.0 means no change; below 1.0 means the detector got worse as time went on. Because each slice has its own queue, the number reflects how well the ranking holds up, not how many alerts a slice happens to draw. The slice edges are fixed on the full test set and do not move between bootstrap resamples. The value is null when the first slice has no fraud or a recall of zero.

### Null reason codes

A detector that cannot explain its scores (it does not implement `explain`) gets null for `reason_code_coverage` and `reason_code_stability`: `estimate`, `lo` and `hi` are all `null` and `n_valid` is 0. The runner never fills in a number for a detector that gives no reasons. `reason_code_stability` is a single pass, so its `lo` and `hi` are always null and `n_valid` is 1 when it is defined.

### Intervals

Each statistic carries a 95% percentile bootstrap interval: resample the test rows with replacement `n_boot` times, recompute the statistic, and take the 2.5th and 97.5th percentiles. Fraud arrives in bursts, so the resampling keeps whole fraud cases together, and a legitimate row is grouped with the other rows of its account. Resamples where the statistic is undefined (for example, no fraud drawn) are dropped and counted: `n_valid` is the number that remained. `reason_code_coverage` resamples the alerted rows one by one. Across seeds, the summary gives each statistic's mean, standard deviation and a percentile bootstrap interval of the mean.

The timing metrics have no interval.

## Run a config

```bash
fraudkernel bench run experiments/smoke.yaml
fraudkernel bench run experiments/smoke.yaml --json --out my_result.json
```

The repo ships two configs. `experiments/smoke.yaml` is a small `fk-bench-v2` run for trying the runner end to end; it is not the frozen spec, so its numbers are not comparable. `experiments/gb_pit.yaml` runs the gradient boosting baseline on `fk-bench-v2` at the frozen size (four scenarios, seeds 0 to 9, 2,000,000 events). v2 keeps the v1 worlds, seeds, split and budget, so its first four metrics equal the `fk-bench-v1` gb_pit numbers. It takes hours at full size.

### Config fields

```yaml
name: my_run                 # letters, digits, _ . -; becomes the default result file name
benchmark: fk-bench-v2       # fk-bench-v1 (four metrics only) or fk-bench-v2
scenarios: [cnp_card_testing, app_scam_mules, ato_payout_change, promo_abuse]
seeds: [0, 1, 2]
n_events: 20000              # events per world; at least 1000
detector:
  name: gradient_boosting    # a registered detector (fraudkernel detectors list)
  params: {}                 # constructor arguments
features:
  kind: pit                  # point-in-time features; the only kind the runner supports
  include_raw: true          # also hand over the raw observable columns
  use_labels: true           # use labels that had arrived before each event
metrics:                     # any of the metrics above; no repeats
  - recall_at_budget
  - drift_degradation
  - score_median_us
ci:
  n_boot: 200                # bootstrap resamples
latency:
  n_events: 200              # single events timed for the timing metrics
```

`fk-bench-v1` accepts only the four v1 metrics. The runner checks the detector's declared column needs before any world is built: a detector that asks for a truth or label-process column is refused. A run is the frozen spec only when its scenarios, seeds and `n_events` equal the benchmark's; the result file records this as `dataset.full_spec`.

### Command-line options

| Option | Effect |
| --- | --- |
| `--scenarios`, `--seeds`, `--n-events` | Override the config. The recorded config hash is of what actually ran. |
| `--workers N` | Run N worker processes, one task per scenario and seed. The deterministic part of the result does not change with N. |
| `--out PATH` | Result file. Default `leaderboard/results/<name>.json`. |
| `--json` | Print one JSON document on stdout, for errors too: `{"out", "exit_code", "result"}` on success, `{"error", "message", "exit_code"}` on failure. |

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | The run finished and the result file is written. |
| 1 | Runtime error: something raised while the detector or the benchmark ran, for example a `ValueError` inside a detector's `fit` or `score`. One line on stderr (or in the `--json` document), no traceback. |
| 2 | Usage error: the config file does not exist, or `--workers` is below 1. |
| 3 | The config or schema failed validation: bad YAML, unknown metric, detector, scenario or feature kind, or a v1 config asking for a v2 metric. Also the detector's requirements ask for something this release does not build (graph or sequence views, a `NotImplementedError`). |
| 4 | Leakage: the detector's requirements name a truth, label-process or unknown column. |

## The result file

One JSON file with sorted keys. Its parts:

- `benchmark`, `config_name`, `config_sha256` (a hash of the config that ran), `detector` (name, parameters, version) and `dataset` (scenarios, seeds, `n_events`, `full_spec`).
- `rows`: one entry per scenario and seed, with each metric as `{estimate, lo, hi, n_valid}` and the counts `test_rows`, `test_fraud` and `test_cases`, so you can see how little data an interval rests on.
- `summary`: per scenario and metric, the mean, standard deviation and interval across seeds.
- `code` (package version and, in a git checkout, the commit) and `environment` (Python and library versions).
- `timing`: per scenario and seed, `fit_seconds`, `score_median_us` and `score_p99_us`.

**The deterministic part is everything except `timing`.** For the same config, code and library versions, two runs give identical text there. The timing block is wall-clock time, so it varies from run to run and from machine to machine; never compare it across machines. The timing metrics are therefore kept out of `rows` and `summary`.

The committed run of `experiments/gb_pit.yaml` is `leaderboard/results/gb_pit.json` (40 rows). It was computed by three worker processes side by side on a shared machine, so its timing block is not a clean latency measurement. The values in the YAML above are illustrative.
