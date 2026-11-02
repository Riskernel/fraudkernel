# fraudlab

**Your 99% AUC fraud model is lying to you.**

fraudlab is an open-source lab for production fraud data science. It replaces Kaggle's `creditcard.csv`
(European cards, PCA features, random split) with a realistic synthetic fraud world, then backtests your
model the way a real fraud team has to live with it: chargebacks that arrive late, friendly-fraud label noise,
labels only on reviewed alerts, mule chains and shared devices, several payment rails, a fixed alert budget
and dollar losses.

![Same model, same simulated data, honest time split: app_scam_mules scores AUC 0.989 yet recall 0.754 at a 1% alert budget; in cnp_card_testing recall is 0.620 on the honest split against 0.770 on a naive random split](docs/assets/headline.gif)

*Source: [notebook 01](notebooks/01_the_creditcard_csv_trap.ipynb), gradient boosting, mean of 3 seeds, 100,000
simulated events per scenario. In `app_scam_mules` fraud is 0.51% of the honest test window, so a 1% alert
queue has room for all of it, and a model with AUC 0.989 still misses about a quarter (recall 0.754). In
`cnp_card_testing`, the `creditcard.csv` analog, a random split reports AUC 0.989 and recall 0.770; the honest
time split gives 0.936 and 0.620. The random split is not uniformly optimistic: the gap is mixed in the other
three scenarios. Either way, it is not the number you will see in production. Dashed boxes mark the most any
model could catch at that budget.*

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
