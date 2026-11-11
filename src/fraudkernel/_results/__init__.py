"""Packaged copies of the result files the notebooks read (``results.json``, ``creditcard_split.json``).

``scripts/make_results.py`` and ``scripts/creditcard_split.py`` write them here as well as to ``results/``
(through ``scripts/sync_packaged_results.py``), never by hand; ``tests/test_packaged_results.py`` fails if a copy differs
from ``results/``. Notebook 01 reads the local ``results/`` file when it exists and falls back to these on Colab, where
the repository is not checked out.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from typing import Any

NAMES = ("results.json", "creditcard_split.json")


def read_text(name: str) -> str:
    """The packaged copy of a result file as text (raises ``FileNotFoundError`` if it was not shipped)."""
    if name not in NAMES:
        raise FileNotFoundError(f"{name!r} is not a packaged result file; choose from {NAMES}")
    return files(__package__).joinpath(name).read_text(encoding="utf-8")


def load(name: str, *local: str | Path) -> Any:
    """Parsed JSON for ``name``: the first existing path in ``local`` wins, else the packaged copy."""
    for p in local:
        if Path(p).exists():
            return json.loads(Path(p).read_text(encoding="utf-8"))
    return json.loads(read_text(name))
