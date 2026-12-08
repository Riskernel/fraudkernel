"""Run the bench on the dbdt folder detector without installing the papers distribution.

`bench run` finds detectors by entry point, and the fraudkernel-papers distribution is not installed in the shared venv, so the
folder detector is loaded from its folder first (the loader `papers check` uses), then the CLI runs the config.

    PYTHONPATH=src python research/papers/dbdt/run_bench.py research/papers/dbdt/config.yaml \\
        --out research/papers/dbdt/results/dbdt_reduced.json
"""

import sys
from pathlib import Path

from fraudkernel.bench.papers_check import _import_detector
from fraudkernel.cli import main

if __name__ == "__main__":
    _import_detector(Path(__file__).resolve().parent, "dbdt")
    sys.exit(main(["bench", "run", *sys.argv[1:]]))
