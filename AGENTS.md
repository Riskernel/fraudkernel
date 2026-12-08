# AGENTS.md

Instructions for coding agents (and people) working in this repository. The longer picture is in ARCHITECTURE.md; the
human-facing rules are in CONTRIBUTING.md.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,ml,viz,docs]'
```

Python 3.10 or newer. Core dependencies are numpy, pandas, pyarrow and scikit-learn; everything else is an optional extra.

## Commands

```bash
fraudkernel simulate --list                       # fraud scenarios the simulator knows
fraudkernel simulate <scenario> -n 100000 --seed 0 -o out/   # Parquet or CSV plus a JSON data card
fraudkernel audit scores.parquet --json audit.json # grade your own scores; writes a local HTML report, uploads nothing
fraudkernel schema                                # the typed contracts
fraudkernel detectors                             # registered detectors
fraudkernel bench run experiments/smoke.yaml      # run one benchmark config, writes a result file
```

Run `fraudkernel --help` for the current list. Exit code 0 means success, non-zero means failure.

## Gates (run before you say a change is done)

```bash
scripts/gate.sh
```

It runs `ruff check .`, `ruff format --check .`, `pyright`, `pytest` with the 90 percent coverage floor,
`mkdocs build --strict` and a secret scan (gitleaks), reports every failure, and ends with `GATE: PASS` or `GATE: FAIL`.
In a git worktree it puts that tree's `src` first on `PYTHONPATH`, so it tests the code in front of you. For one test file,
run `PYTHONPATH=src python -m pytest -q -p no:cacheprovider tests/<file>.py`.

## Contracts

- `BaseDetector` (`fit(TrainView)`, `score(ScoreView)`, higher is riskier) is the one detector interface. The harness hands a
  detector only what was knowable at the cutoff, so a detector cannot see the future.
- The typed schemas in `fraudkernel.schema` (Event, Score, config and result models) export JSON Schema.
- Experiments are flat YAML files under `experiments/`, checked by typed models.
- Layering is enforced by `tests/test_import_direction.py`: a lower layer never imports a higher one.

## Rules that fail review

- Seeded and deterministic: the same seed gives the same data. No global random state. Vectorized numpy and pandas, not
  Python loops over events.
- No pickle for models or data (a test fails on any use). Save models in plain, non-executable formats.
- Every number in the README, docs or a notebook comes from a run output in this repo or a cited public source.
- Never tune the simulator to make a headline bigger; change the text instead.
- Only open-licensed datasets, downloaded from source and never redistributed. Never copy GPL or unlicensed code; write the
  method from the paper.
- Adversarial content is framed as "evade a detector on synthetic data", never as guidance for real fraud.
- Add a test for every behaviour you add or fix. Commit with a `Signed-off-by` line (`git commit -s`).
- Do not edit LICENSE, NOTICE or licence lines.
