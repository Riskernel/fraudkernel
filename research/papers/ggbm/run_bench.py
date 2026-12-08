"""Run this folder's config through fk-bench.

The detector is registered in this process before the CLI starts, so a `--workers` pool created from it inherits the
registration (fork). Example: `python research/papers/ggbm/run_bench.py --workers 2 --scenarios cnp_card_testing --seeds 0`.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    from fraudkernel.bench.papers_check import _import_detector
    from fraudkernel.cli import main as cli_main

    _import_detector(HERE, "ggbm")
    extra = list(sys.argv[1:] if argv is None else argv)
    cmd = ["bench", "run", str(HERE / "config.yaml"), "--out", str(HERE / "results" / "ggbm.json"), *extra]
    return cli_main(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
