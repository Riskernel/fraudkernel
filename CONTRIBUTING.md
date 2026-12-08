# Contributing to fraudkernel

Thanks for helping. Small, well-tested changes are the easiest to merge. Look for issues labelled
`good first issue`; drafts live in [docs/good_first_issues.md](docs/good_first_issues.md).

## Setup

```bash
git clone https://github.com/Riskernel/fraudkernel && cd fraudkernel
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev,ml,viz]'
```

## Checks before a pull request

```bash
pytest
ruff check .
mkdocs build --strict
```

CI also executes the notebooks and runs a secret scan (gitleaks). `scripts/gate.sh` puts the tree it runs in first on
`PYTHONPATH` and aborts if `fraudkernel` still imports from another checkout (an editable install points at one tree), so
a git worktree gate tests its own code.

## Ground rules

- **Seeded and deterministic.** Same seed, same data. No global random state.
- **Vectorized.** numpy/pandas operations, not Python loops over events.
- **Core dependencies stay small:** numpy, pandas, pyarrow, scikit-learn. Anything else is an optional extra.
- **No unbacked numbers.** Every number in the README, docs or a notebook comes from a run output in this repo
  or a cited public source. Simulator defaults are either cited or labelled "illustrative".
- **Never tune the simulator to make a headline bigger.** If a result is weaker than hoped, change the text.
- **Standard published methods only.** Cite the paper or documentation for anything non-obvious. Do not
  contribute material from an employer or any confidential source.
- **Adversarial content** is framed as "evade a detector on synthetic data", never as guidance for real fraud.
- Add a test for every behavior you add or fix.

## Sign-off (Developer Certificate of Origin)

Every commit in a pull request carries a `Signed-off-by` line. It says you wrote the change, or have the right to submit it
under the project's licence (the text is at https://developercertificate.org). Add it with:

```bash
git commit -s -m "Add the thing"          # new commit
git commit --amend -s --no-edit           # last commit
git rebase --signoff main                 # every commit on your branch
```

The `dco` check runs `scripts/check_dco.sh` on each pull request and lists any commit without the line. The sign-off email
must be the commit's author or committer email. Commits by bots are skipped.

## Licensing

By contributing you agree your code is released under the Apache License 2.0 and your prose under CC BY 4.0. Every commit carries a `Signed-off-by` line (`git commit -s`), which is the Developer Certificate of Origin.
