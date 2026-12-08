"""Copy the result files the notebooks read from results/ into src/fraudkernel/_results/ (package data).

    python scripts/sync_packaged_results.py

``make_results.py`` and ``creditcard_split.py`` call ``sync()`` after they write into the repository's ``results/``, so the
packaged copy is always a byte-for-byte copy made by a script. Colab installs the package without the repository checkout,
and notebook 01 falls back to these copies there. A file that does not exist yet in ``results/`` is skipped.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("results.json", "creditcard_split.json")


def sync(results_dir: Path | None = None) -> list[str]:
    src = results_dir or ROOT / "results"
    dst = ROOT / "src" / "fraudkernel" / "_results"
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in NAMES:
        if (src / name).exists():
            shutil.copyfile(src / name, dst / name)
            copied.append(name)
    return copied


if __name__ == "__main__":
    print("packaged", sync())
