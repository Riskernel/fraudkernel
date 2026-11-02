# fraudlab

**Your 99% AUC fraud model is lying to you.**

fraudlab is an open-source lab for production fraud data science. It replaces Kaggle's `creditcard.csv`
(2013 European cards, PCA features, random split) with a realistic synthetic fraud world, then backtests your
model the way a real fraud team has to live with it: chargebacks that arrive late, friendly-fraud label noise,
labels only on reviewed alerts, mule chains and shared devices, several payment rails, a fixed alert budget
and dollar losses.

![Same model, same simulated data: AUC is 0.94 to 0.99 in all four scenarios, but recall at a 1% alert budget is 0.54 to 0.78](docs/assets/headline.gif)

*Source: [notebook 01](notebooks/01_the_creditcard_csv_trap.ipynb), gradient boosting, mean of 3 seeds, 100,000
simulated events each, honest time split. In `promo_abuse` the model scores AUC 0.978 yet catches 54% of fraud
at a 1% alert budget. AUC measures ranking; your team lives on what fits in the review queue. The naive random
split is not uniformly optimistic: it differs from the honest split by -20 to +15 percentage points of recall,
depending on the scenario (in `promo_abuse` part of that gap is the two test windows' different fraud rates, which cap recall at a 1% budget; notebook 01 prints the ceiling). Either way, it is not the number you will see in production.*

## Quickstart

```bash
pip install fraudlab        # until the first release: pip install -e .
python -c "import fraudlab; print(fraudlab.make('cnp_card_testing', seed=0, n_events=100_000).shape)"
jupyter notebook notebooks/01_the_creditcard_csv_trap.ipynb
```

[![tests](https://github.com/ashachar/fraudlab/actions/workflows/tests.yml/badge.svg)](https://github.com/ashachar/fraudlab/actions/workflows/tests.yml)
[![notebooks](https://github.com/ashachar/fraudlab/actions/workflows/notebooks.yml/badge.svg)](https://github.com/ashachar/fraudlab/actions/workflows/notebooks.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-docs)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

## What is inside

- `fraudlab.sim`: four seeded, deterministic scenarios (card-not-present with card testing, instant payments
  and APP scams with mule chains, account takeover with a payout-method change, sign-up and promo abuse).
- `fraudlab.features`: point-in-time rolling and velocity features, with a test that proves no future leakage.
- `fraudlab.eval`: time split that respects label maturity, recall at an alert budget, dollar-weighted recall,
  false positives per true positive, recall per typology, per-event scoring time.
- Baselines: hand rules, gradient boosting and IsolationForest, with a reproducible score table.
- Case notebooks that recreate real fraud patterns in the simulator and mark the first detectable signal:
  [001 The Infinite Money Glitch](notebooks/02_the_infinite_money_glitch.ipynb),
  [010 New Payout Method Added](notebooks/03_new_payout_method_added.ipynb),
  [015 Small-dollar tests on donation forms](notebooks/04_card_testing_on_donation_forms.ipynb). Facts about each real case come only from the sources the notebook cites.
- [LANDSCAPE.md](LANDSCAPE.md): public datasets, open-source tools, papers and regulation, with an honest critique of each.

Docs: see [docs/](docs/index.md) (`mkdocs serve` after `pip install -e '.[dev]'`).

## About

Built by Amir Shachar, former Head of Fraud Data Science at NICE Actimize, named inventor on 12 patent
filings, founder of [Riskernel](https://riskernel.com/?r=gh-fraudlab).

Missed Signals, a video channel dissecting real fraud cases, is coming soon.

## Contributing and citing

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/good_first_issues.md](docs/good_first_issues.md). Please follow the
[Code of Conduct](CODE_OF_CONDUCT.md). To cite, use [CITATION.cff](CITATION.cff).

## License

Code: MIT ([LICENSE](LICENSE)). Prose and notebook text: CC BY 4.0 ([LICENSE-docs](LICENSE-docs)).
