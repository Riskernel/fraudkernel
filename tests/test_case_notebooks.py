"""The case notebooks execute cleanly, fast, with charts, and follow the repo's copy rules."""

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
EXPECTED = {
    "002_revolut_refund_flaw", "003_customer_list_padding", "004_the_ledger_gap", "005_arup_deepfake_cfo",
    "006_bangladesh_bank_swift", "007_partner_settlement_gap", "008_009_refunds_and_resets", "011_pig_butchering_ramps",
    "012_bybit_laundering", "013_onlyfake_fake_ids", "014_contact_your_bank", "016_good_customer_then_gone",
    "017_ghost_students", "018_welcome_bonus_farm",
    "019_ppp_fintech_lenders", "020_mules_for_hire",
}  # fmt: skip
BUDGET_S = 180.0  # free Colab budget per notebook, scaled by machine load (see test_notebook_runs_under_budget...)


def test_case_notebooks_exist():
    assert {p.stem for p in CASES} == EXPECTED


@pytest.fixture(scope="module", params=CASES, ids=lambda p: p.stem)
def executed(request, load_factor):
    nb = nbformat.read(request.param, as_version=4)
    before = load_factor()
    t = time.perf_counter()
    res = {"metadata": {"path": str(ROOT / "notebooks")}}
    NotebookClient(nb, timeout=int(3 * BUDGET_S * before), kernel_name="python3", resources=res).execute()  # hang guard only
    return nb, time.perf_counter() - t, max(before, load_factor())


def test_notebook_runs_under_budget_with_charts_and_no_errors(executed):
    """Wall time is checked against the Colab budget times the machine's load per CPU (never below 1), sampled before and after,
    because a fixed wall limit on a shared, oversubscribed box measures the load as much as the notebook (a heavy notebook
    took 192 s against 180 s there). On an idle machine the limit is the documented 180 s."""
    nb, secs, factor = executed
    assert secs < BUDGET_S * factor, f"{secs:.0f} s against {BUDGET_S:.0f} s x load factor {factor:.2f}"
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
        assert "founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)" in text, p.name
        assert "illustrative" in text.lower(), p.name
        assert "from fraudkernel import viz" in "\n".join(c.source for c in code), p.name


def test_copy_rules_in_case_notebooks():
    for p in CASES:
        text = p.read_text()
        assert not re.search(r"pat[e]nt", text, re.I), p.name
        assert not re.search(r"riskernel\s*(?:\u2122|\u00ae)", text, re.I), p.name


def test_no_private_paths_in_case_notebooks():
    """Saved outputs must not carry a home directory or a kernel temp path (a warning prints its file path, so fix the
    warning's cause instead of editing the output)."""
    for p in CASES:
        text = p.read_text()
        assert "/home/" not in text, p.name
        assert "/Users/" not in text, p.name
        assert "ipykernel_" not in text, p.name
