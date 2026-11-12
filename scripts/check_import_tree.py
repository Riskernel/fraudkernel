"""Fail unless `fraudkernel` imports from `<repo root>/src`.

The shared venv holds an editable install pointing at the primary checkout, so a gate run in a git worktree
(or on another branch's tree) would silently test the primary checkout's code. `scripts/gate.sh` runs this
check first. Usage: python scripts/check_import_tree.py [REPO_ROOT]   (default: the parent of scripts/).
Exit 0 when the import resolves under REPO_ROOT/src, exit 1 with a message otherwise.
"""

from __future__ import annotations

import sys
from pathlib import Path


def check(root: Path) -> str | None:
    """Return None when fraudkernel imports from root/src, else an error message."""
    expected = (root / "src").resolve()
    try:
        import fraudkernel
    except ImportError as exc:
        return f"cannot import fraudkernel ({exc}); expected it under {expected}"
    origin = getattr(fraudkernel, "__file__", None)
    if origin is None:
        return f"fraudkernel has no __file__; expected it under {expected}"
    actual = Path(origin).resolve()
    if expected not in actual.parents:
        return (
            f"fraudkernel imported from {actual}, not from {expected}. "
            f"The gate would test another tree's code. Fix: export PYTHONPATH={expected}"
        )
    return None


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(__file__).resolve().parent.parent
    error = check(root)
    if error:
        print(f"IMPORT-TREE CHECK FAILED: {error}", file=sys.stderr)
        return 1
    print(f"import-tree ok: fraudkernel comes from {root.resolve() / 'src'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
