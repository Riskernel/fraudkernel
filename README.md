# fraudlab

**Your 99% AUC fraud model is lying to you.**

fraudlab is an open-source lab for production fraud data science. It replaces Kaggle's `creditcard.csv`
(2013 European cards, PCA features, random splits) with a realistic synthetic fraud world: chargeback labels
that arrive late, friendly-fraud label noise, labels only on reviewed alerts, mule chains and shared devices,
several payment rails, alert budgets and dollar losses. Then it backtests your model the way a real fraud
team would have to live with it.

![Same model, same simulated data: AUC is 0.94 to 1.00 in all four scenarios, but recall at a 1% alert budget is 0.54 to 1.00](docs/assets/headline.gif)

*From [notebook 01](notebooks/01_the_creditcard_csv_trap.ipynb), mean of 3 seeds, 100,000 simulated events each, honest time split. In `promo_abuse` the model scores AUC 0.978 but catches 54% of fraud at a 1% alert budget; in `cnp_card_testing` AUC 0.936 and recall 62%. The naive random split differs from the honest one by -20 to +15 percentage points of recall depending on the scenario, so it is reported as measured, not as a headline. `app_scam_mules` is still near-perfectly separable in this version (see [docs/design.md](docs/design.md), section 3.6).*

[![tests](https://github.com/ashachar/fraudlab/actions/workflows/tests.yml/badge.svg)](https://github.com/ashachar/fraudlab/actions/workflows/tests.yml)
[![notebooks](https://github.com/ashachar/fraudlab/actions/workflows/notebooks.yml/badge.svg)](https://github.com/ashachar/fraudlab/actions/workflows/notebooks.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Docs: CC BY 4.0](https://img.shields.io/badge/docs-CC%20BY%204.0-lightgrey.svg)](LICENSE-docs)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

## Quickstart

```bash
pip install fraudlab        # until the first release: pip install -e .
python -c "import fraudlab; print(fraudlab.make('cnp_card_testing', seed=0, n_events=100_000).shape)"
```

Open the first notebook, `notebooks/01_the_creditcard_csv_trap.ipynb`, to see the naive random-split protocol
next to an honest time-based backtest on the same data.

## What is inside

- `fraudlab.sim`: four seeded, deterministic scenarios (card-not-present with card testing, instant payments
  and APP scams with mule chains, account takeover with a payout-method change, sign-up and promo abuse).
- `fraudlab.features`: point-in-time rolling and velocity features, with a test that proves no future leakage.
- `fraudlab.eval`: time split that respects label maturity, recall at an alert budget, dollar-weighted recall,
  false positives per true positive, recall per typology, per-event scoring time.
- Baselines: hand rules, gradient boosting, IsolationForest, with a reproducible score table.
- Case notebooks that recreate real fraud patterns in the simulator and mark the first detectable signal:
  [001 The Infinite Money Glitch](notebooks/02_the_infinite_money_glitch.ipynb),
  [010 New Payout Method Added](notebooks/03_new_payout_method_added.ipynb),
  [015 One Dollar to the Red Cross](notebooks/04_one_dollar_to_the_red_cross.ipynb). Facts about the real cases come only from the sources cited in each notebook.
- [LANDSCAPE.md](LANDSCAPE.md): public datasets, open-source tools, papers and regulation, with honest critique.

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
