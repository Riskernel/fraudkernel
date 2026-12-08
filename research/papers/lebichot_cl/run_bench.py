"""Run `fraudkernel bench run` on this folder's config without installing the paper distribution.

The folder's detector is loaded the way `fraudkernel papers check` loads it, which registers it under the folder name; then the
ordinary bench command runs. Extra arguments go to `bench run`:

    python research/papers/lebichot_cl/run_bench.py --workers 2 --out research/papers/lebichot_cl/results/lebichot_cl.json
"""

from __future__ import annotations

import sys
from pathlib import Path

from fraudkernel.bench.papers_check import _import_detector  # noqa: PLC2701 - the loader papers check uses
from fraudkernel.cli import main
from fraudkernel.detectors import registry

HERE = Path(__file__).resolve().parent


def load_detector() -> None:
    """Import `detector.py` of this folder so `lebichot_cl` is registered in this process."""
    registry.unregister(HERE.name)
    _import_detector(HERE, HERE.name)


if __name__ == "__main__":
    load_detector()
    raise SystemExit(main(["bench", "run", str(HERE / "config.yaml"), *sys.argv[1:]]))
