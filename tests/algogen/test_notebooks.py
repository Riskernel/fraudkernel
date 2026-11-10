"""Each recipe notebook must run top to bottom with no API key and no network, from the shipped cassettes."""

from __future__ import annotations

import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("algogen_r*.ipynb"))


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_without_a_key_and_under_the_colab_budget(path, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    nb = nbformat.read(path, 4)
    start = time.time()
    NotebookClient(nb, timeout=170, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    assert time.time() - start < 180
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "spend: $0.00" in text  # every model answer came from a cassette


def test_the_recipe_notebooks_are_the_expected_ones():
    assert [p.name for p in NOTEBOOKS] == [
        "algogen_r1_rule_proposer.ipynb", "algogen_r2_feature_proposer.ipynb", "algogen_r3_case_to_scenario.ipynb",
        "algogen_r4_scores_vs_proposes.ipynb", "algogen_r5_grounded_narrative.ipynb", "algogen_r6_attack_variants.ipynb",
    ]  # fmt: skip
