"""Run the benchmark with this folder's detector without installing the package.

Usage (from the repository root): `python research/papers/catchm/run_bench.py [bench run options]`. It loads detector.py the way
`fraudkernel papers check` does, so the detector registers as "catchm", then calls the same `bench run` command on config.yaml.
With no options the result is written to results/catchm.json and the run uses two worker processes.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fraudkernel.bench.papers_check import _import_detector
from fraudkernel.cli import main

FOLDER = Path(__file__).resolve().parent


def run(extra: list[str] | None = None) -> int:
    _import_detector(FOLDER, FOLDER.name)
    args = ["bench", "run", str(FOLDER / "config.yaml")]
    opts = list(sys.argv[1:] if extra is None else extra)
    if "--out" not in opts:
        opts += ["--out", str(FOLDER / "results" / "catchm.json")]
    if "--workers" not in opts:
        opts += ["--workers", "2"]
    return int(main(args + opts) or 0)


if __name__ == "__main__":
    raise SystemExit(run())
