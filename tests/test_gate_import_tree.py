"""The gate must fail fast when fraudkernel imports from a different tree than the one being gated."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECK = ROOT / "scripts" / "check_import_tree.py"
GATE = ROOT / "scripts" / "gate.sh"


def _run(root: Path, pythonpath: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(pythonpath)}
    return subprocess.run([sys.executable, str(CHECK), str(root)], env=env, capture_output=True, text=True, timeout=60)


def test_import_tree_check_fails_on_foreign_tree_and_passes_on_own(tmp_path: Path) -> None:
    other = tmp_path / "other" / "src" / "fraudkernel"
    other.mkdir(parents=True)
    (other / "__init__.py").write_text("")
    foreign = _run(ROOT, tmp_path / "other" / "src")
    assert foreign.returncode != 0
    assert str(other / "__init__.py") in foreign.stderr
    own = _run(ROOT, ROOT / "src")
    assert own.returncode == 0, own.stderr


def test_gate_prepends_src_and_checks_before_any_step() -> None:
    text = GATE.read_text()
    prepend = text.index('export PYTHONPATH="$PWD/src')
    check = text.index("check_import_tree.py")
    first_step = text.index("step ruff-check")
    assert prepend < check < first_step
    assert check < text.index("step pytest-coverage")
