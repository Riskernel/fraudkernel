"""The five case notebooks execute cleanly, fast, with charts, and follow the repo's copy rules."""

from __future__ import annotations

import re
import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]
CASES = sorted((ROOT / "notebooks" / "cases").glob("*.ipynb"))
EXPECTED = {"004_the_ledger_gap", "008_009_refunds_and_resets", "016_good_customer_then_gone",
            "018_welcome_bonus_farm", "020_mules_for_hire"}  # fmt: skip
BUDGET_S = 180.0  # free Colab budget per notebook


def test_five_case_notebooks_exist():
    assert {p.stem for p in CASES} == EXPECTED


@pytest.fixture(scope="module", params=CASES, ids=lambda p: p.stem)
def executed(request):
    nb = nbformat.read(request.param, as_version=4)
    t = time.perf_counter()
    res = {"metadata": {"path": str(ROOT / "notebooks")}}
    NotebookClient(nb, timeout=BUDGET_S, kernel_name="python3", resources=res).execute()
    return nb, time.perf_counter() - t


def test_notebook_runs_under_budget_with_charts_and_no_errors(executed):
    nb, secs = executed
    assert secs < BUDGET_S
    outs = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])]
    assert not [o for o in outs if o.output_type == "error"]
    assert any(o.output_type == "display_data" and "image/png" in o.data for o in outs), "no chart rendered"
    assert any("text/markdown" in o.get("data", {}) for o in outs), "no computed prose"


def test_committed_notebooks_carry_outputs_and_the_footer():
    for p in CASES:
        nb = nbformat.read(p, as_version=4)
        code = [c for c in nb.cells if c.cell_type == "code"]
        assert all(c.execution_count for c in code) and any(c.get("outputs") for c in code), p.name
        text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
        assert "https://riskernel.com/?r=gh-fraudkernel" in text, p.name
        assert "named inventor on 12 patent filings" in text, p.name
        assert "illustrative" in text.lower(), p.name
        assert "from fraudkernel import viz" in "\n".join(c.source for c in code), p.name


def test_copy_rules_in_case_notebooks():
    for p in CASES:
        text = p.read_text()
        stripped = text.replace("named inventor on 12 patent filings", "")
        assert not re.search(r"patent", stripped, re.I), p.name
        assert not re.search(r"\ban algogen|algogens", text, re.I), p.name
        assert "Semi-Discrete" not in text, p.name
