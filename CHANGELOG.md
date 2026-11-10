# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Wave 2 persona-review fixes. Entity ids are now randomly relabelled so no id range carries the label (realism bug fix; every number regenerated). Protocols are compared on the same final-period test rows over 10 seeds with spread. `dollar_recall` uses `loss_usd`. `honest_split(immature=...)`, case-level metrics, cluster bootstrap, `include_raw` features, column roles, `view="observable"`, `fraudkernel.bench` (`fk-bench-v0`). Audit: section 1 renamed to a stability check, empty labels accepted, capacity-limited threshold, full net-benefit curve, provenance block. README and docs no longer carry the inventor line or the 47 ms claim.

- Renamed from fraudlab to fraudkernel.

### Added

- Community files: issue forms (bug, scenario request, case request), `SECURITY.md`, `CODEOWNERS`, a pull request
  template, and drafts of five larger "help wanted" issues in `docs/help_wanted_issues.md`.
- CI on Python 3.10 to 3.13, a wheel-install job, a type check (pyright), a coverage floor of 90% on the core,
  and least-privilege `permissions:` on every workflow.
- `scripts/wheel_smoke.sh`: builds the wheel and runs the quickstart and `fraudkernel audit` from it in a fresh venv.

## [0.1.0]

### Added

- Synthetic fraud simulator with scenarios, label delay and drift.
- Baselines: hand rules, isolation forest, gradient boosting.
- Honest evaluation helpers and a score table.
- Case notebooks and a mkdocs site.
