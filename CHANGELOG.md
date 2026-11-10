# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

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
