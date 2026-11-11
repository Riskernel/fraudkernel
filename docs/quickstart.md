# Quickstart

## Install

```bash
pip install fraudkernel                 # core: numpy, pandas, pyarrow, scikit-learn
pip install "fraudkernel[ml,viz]"       # gradient boosting and charts
pip install "fraudkernel[llm]"          # live model calls for the Algogen™ recipes (replaying cassettes needs no extra)
```

Python 3.10 or newer.

## Make a fraud world

```python
import fraudkernel

events = fraudkernel.make("cnp_card_testing", seed=0, n_events=100_000)
print(events.shape)
```

Scenario names are listed on the [Scenarios](scenarios.md) page. The same seed always returns the same data.

!!! warning "Columns you must not train on"
    The simulated table carries ground truth next to the features: `is_fraud`, `typology`, `case_id`, `hop`, `friendly_fraud`, `loss_usd`. Training on them gives AUC 1.0. `fraudkernel.make(..., view="observable")` drops them; the data card written by `fraudkernel simulate` lists every column's role.

## Compare an honest backtest with a random split

```python
from fraudkernel.baselines import GradientBoosting
from fraudkernel.eval import compare_protocols
from fraudkernel.features import build_features

result = compare_protocols(events, build_features(events), [GradientBoosting], budget=0.01)
print(result)
```

See [Honest evaluation](evaluation.md) for what each column means and the [notebook](notebooks/01_the_creditcard_csv_trap.ipynb)
for the full run.

## From the command line

```bash
fraudkernel simulate cnp_card_testing --seed 0 -o events   # writes events/cnp_card_testing_seed0.parquet and a .json sidecar
fraudkernel audit scores.parquet -o report.html      # your own scores, labels and times; runs locally
# audit a simulated file (its old rule score is `legacy_score`, its late label is `observed_label`):
fraudkernel simulate app_scam_mules -o sim
fraudkernel audit sim/app_scam_mules_seed0.parquet --score legacy_score --label observed_label --unlabelled negative -o sim.html
# --unlabelled drop (default) grades only labelled rows, a selected sample; negative counts rows without a label as legitimate
fraudkernel recipes                                  # list the Algogen™ recipes that ship in this version
```

## Run a recipe with no API key

Open the [R1 notebook](notebooks/algogen_r1_rule_proposer.ipynb) or run it locally. Recorded model responses ship in the
package, so nothing calls a model.

## Install for development

```bash
pip install -e '.[dev,ml,viz]'
pytest
```

Extras: `ml` (gradient boosting), `viz` (matplotlib), `llm` (Anthropic and OpenAI-compatible clients), `dev` (tests, lint, docs
tools). See [Contributing](contributing.md).
