"""Run this folder's bench config: `python research/papers/apate/run_bench.py [bench run options]`.

Importing the folder registers the detector under its folder name, so no install of fraudkernel-papers is needed.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fraudkernel import cli
from fraudkernel.bench.papers_check import _import_detector
from fraudkernel.detectors.registry import unregister

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    extra = list(sys.argv[1:] if argv is None else argv)
    unregister("apate")  # a copy installed as fraudkernel-papers would otherwise clash with the folder's registration
    _import_detector(HERE, "apate")
    return cli.main(["bench", "run", str(HERE / "config.yaml"), *extra])


if __name__ == "__main__":
    raise SystemExit(main())
