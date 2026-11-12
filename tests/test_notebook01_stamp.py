"""Notebook 01's picture cell carries a hash of its own source, so edited drawing code with stale stored output fails here.

The picture cell prints ``drawing-code stamp: <sha256(source)[:12]>`` when it runs (the hash is of the cell text IPython
executed). The check compares that stored stamp with the hash of the stored cell source; it never compares pixels.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb"
STAMP = re.compile(r"drawing-code stamp: ([0-9a-f]{12})")


def _picture_cell(nb):
    cells = [c for c in nb.cells if c.cell_type == "code" and "headline.gif" in c.source and "drawing-code stamp" in c.source]
    assert len(cells) == 1, "exactly one cell draws the headline picture and prints the stamp"
    return cells[0]


def _stamps(cell) -> list[str]:
    text = "".join(o.get("text", "") for o in cell.outputs if o.get("output_type") == "stream")
    return STAMP.findall(text)


def _hash(source: str) -> str:
    return hashlib.sha256(source.encode()).hexdigest()[:12]


def test_stored_picture_output_was_made_by_the_current_drawing_code():
    cell = _picture_cell(nbformat.read(NB, as_version=4))
    stamps = _stamps(cell)
    assert stamps, "the picture cell has no stored stamp: execute notebook 01 (python scripts/build_notebook01.py)"
    assert stamps == [_hash(cell.source)], (
        "notebook 01's drawing code changed since its stored output was rendered: "
        "re-run python scripts/build_notebook01.py (it also rewrites docs/assets/headline.gif)"
    )


def test_the_notebook_cell_is_the_build_script_source():
    spec = importlib.util.spec_from_file_location("build_notebook01", ROOT / "scripts" / "build_notebook01.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert _picture_cell(nbformat.read(NB, as_version=4)).source == mod.PICTURE


def test_a_drift_in_the_source_is_caught():
    cell = _picture_cell(nbformat.read(NB, as_version=4))
    assert _hash(cell.source.replace("set_alpha(0.3)", "set_alpha(0.4)")) != _stamps(cell)[0]
