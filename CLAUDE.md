# fraudlab

Open-source lab for production fraud data science, by Amir Shachar (founder of Riskernel, riskernel.com).
Plan of record: `~/.claude/plans/zippy-twirling-gosling.md` (approved by Amir 2026-11-01 ET). Work list: `TASKS.md`.

## Decisions (Amir approved the plan 2026-11-01)

- Name `fraudlab`; GitHub `ashachar/fraudlab` (identity `amir.shachar.se@gmail.com`); pip package `fraudlab`.
- The GitHub repo stays PRIVATE until Amir approves launch (gate G1). Never change visibility, enable Pages, publish to
  PyPI, Kaggle or Hugging Face, open PRs on other repos, or post anywhere without his approval.
- License: MIT for code, CC BY 4.0 for docs and notebooks' prose.
- The simulator is written from scratch. Never copy code from the private Riskernel benchmark
  (`~/Projects/riskernel/whitepaper/benchmarks/rkbench`); its release is Amir's gate G5.
- One flagship repo; every page links riskernel.com with the `?r=` referral token (see `TASKS.md`).

## Hard content rules

- **Algogens only.** Never mention Semi-Discrete Calculus or detachment.
- **Patent wording is inventor only.** Amir is a "named inventor on 12 patent filings". Never say Riskernel or fraudlab
  owns, uses or implements a patent.
- **No former employer's methods or material.** 8 filings are assigned to NICE Actimize and 3 to Skyhawk Security
  (`~/Projects/riskernel/context/patents.json`: class imbalance, quantile estimation, rule generation, explanation-based
  feature selection, ML model testing, federated anomaly detection, and others). Use only standard published methods and
  Amir's published Algogens. No employer-confidential content, customer data or internal numbers.
- **No unbacked numbers.** Every number in README, docs or notebooks comes from a run output in this repo or a cited
  public source. Simulator defaults are either cited or labelled "illustrative". Riskernel product claims, if any, stay at
  "47 ms median (under 50 ms)"; no customers, SLA or P99 figures. No Riskernel whitepaper results until Amir says the
  paper is live.
- **Simulator parameters are set for realism and documented before the headline notebook runs.** Never tune them to make
  a headline bigger. If a result is weaker than hoped, the text changes, not the data.
- **No bought stars, star swaps, alt accounts or fake reviews, ever.**
- Adversarial content is framed as "evade a detector on synthetic data", never as how-to guidance for real fraud.
- Run a secret scan (gitleaks) before every push; CI runs it too.

## Engineering

- Python 3.10+. Core deps: numpy, pandas, pyarrow, scikit-learn. Optional extras: xgboost, lightgbm, matplotlib.
- Seeded, deterministic, vectorized. Notebooks must run on free Google Colab in a few minutes.
- Gates: `pytest`, notebook execution (nbclient or papermill) in a clean venv, `mkdocs build --strict`, ruff, gitleaks.
