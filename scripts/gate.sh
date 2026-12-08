#!/usr/bin/env bash
# Local verification gate. Runs every check, reports all failures, exits 1 if any failed.
# Usage: scripts/gate.sh        (run from the repo root, with the dev, viz, docs, ml, serve and mcp extras installed)
# Notebook execution is covered by tests/test_case_notebooks.py inside pytest.
# An optional external claim-number check runs when CHECK_NUMBERS points to an existing script.
cd "$(dirname "$0")/.." || exit 1
# The shared venv's editable install points at the primary checkout. Put THIS tree's src first so a worktree gate
# imports its own code (pytest subprocesses and notebook kernels inherit it), then fail fast if it still does not.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/check_import_tree.py "$PWD" || exit 1
fail=0
step() {
  local name="$1"
  shift
  echo "=== $name"
  if "$@"; then echo "--- $name: PASS"; else echo "--- $name: FAIL"; fail=1; fi
}
step ruff-check ruff check .
step ruff-format ruff format --check .
step pyright pyright
step pytest-coverage python -m pytest --cov=fraudkernel --cov-report=term --cov-fail-under=90
step mkdocs mkdocs build --strict
if command -v gitleaks >/dev/null 2>&1; then
  step gitleaks gitleaks detect --source . --no-banner
else
  echo "--- gitleaks: FAIL (binary not installed)"
  fail=1
fi
CHECK="${CHECK_NUMBERS:-}"
if [ -n "$CHECK" ] && [ -f "$CHECK" ]; then
  step check-numbers python "$CHECK" README.md docs/results.md
fi
[ "$fail" -eq 0 ] && echo "GATE: PASS" || echo "GATE: FAIL"
exit "$fail"
