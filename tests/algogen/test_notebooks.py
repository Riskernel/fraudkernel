"""Each recipe notebook must run top to bottom with no API key and no network, from the shipped cassettes."""

from __future__ import annotations

import time
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("algogen_r*.ipynb"))


COLAB_BUDGET_S = 180.0  # what the docs promise: the notebook runs in a few minutes on free Colab


@pytest.mark.slow
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem)
def test_notebook_runs_without_a_key_and_under_the_colab_budget(path, monkeypatch, load_factor):
    """Run the notebook offline and check wall time against the Colab budget, scaled by machine load.

    Why scaled: a fixed 180 s wall limit measures how busy the machine is as much as the notebook. R2 takes about 146 s on the
    shared box at 42 load on 32 CPUs (factor 1.3), and one run took 192 s on a more crowded moment (nearly all of it two
    cells, `run_feature_guard` 88 s and the promo control 56 s). The budget is COLAB_BUDGET_S times the one-minute load
    average per CPU (never below 1), sampled before and after the run (the larger counts). On an idle machine it is 180 s, as
    documented. The per-cell timeout is only a hang guard, three budgets long.
    """
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    nb = nbformat.read(path, 4)
    before = load_factor()
    start = time.time()
    hang_guard = int(3 * COLAB_BUDGET_S * before)
    NotebookClient(nb, timeout=hang_guard, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    elapsed, factor = time.time() - start, max(before, load_factor())
    assert elapsed < COLAB_BUDGET_S * factor, f"{elapsed:.0f} s against {COLAB_BUDGET_S:.0f} s x load factor {factor:.2f}"
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "spend: $0.00" in text  # every model answer came from a cassette


def test_the_recipe_notebooks_are_the_expected_ones():
    assert [p.name for p in NOTEBOOKS] == [
        "algogen_r1_rule_proposer.ipynb", "algogen_r2_feature_proposer.ipynb", "algogen_r3_case_to_scenario.ipynb",
        "algogen_r4_scores_vs_proposes.ipynb", "algogen_r5_grounded_narrative.ipynb", "algogen_r6_attack_variants.ipynb",
    ]  # fmt: skip


def _r2_cells():
    nb = nbformat.read(ROOT / "notebooks" / "algogen_r2_feature_proposer.ipynb", 4)

    def text(o) -> str:
        data = o.get("data", {})
        return o.get("text", "") or data.get("text/markdown", "") or data.get("text/plain", "")

    return nb, [(c, "".join(text(o) for o in c.get("outputs", []))) for c in nb.cells if c.cell_type == "code"]


def test_r2_conclusion_names_the_kept_spec_that_the_table_shows():
    """The "What this demo shows" text is computed from the result frame, so it names what the table output shows."""
    import re

    nb, cells = _r2_cells()
    table = next(t for c, t in cells if "report.table[[" in c.source and "proposer" in t)
    conclusion = next(t for c, t in cells if "What this demo shows" in t)
    assert "What this demo shows" not in "".join(c.source for c in nb.cells if c.cell_type == "markdown")  # no typed copy
    kept_rows = [ln for ln in table.splitlines() if re.search(r"\skept\s", ln)]
    claimed = re.search(r"proposals in section 2, (\d+|none)", conclusion)
    assert claimed, conclusion
    assert (0 if claimed.group(1) == "none" else int(claimed.group(1))) == len(kept_rows)
    specs = re.findall(r"`([^`]+)` from ", conclusion)
    assert len(specs) == len(kept_rows)
    for spec in specs:
        assert spec in table, f"{spec!r} is named in the conclusion but is not in the table output"
    # the stale hand-typed claims are gone
    assert "geo-distance sum" not in conclusion and "planted" not in conclusion.lower()
    # the positive-control count is the one the control cell printed
    printed = re.search(r"positive control: (\d+) of (\d+) proposals kept", "".join(t for _, t in cells))
    assert printed and f"kept {printed.group(1)} of {printed.group(2)} proposals" in conclusion


def test_r3_label_window_cell_shows_an_inert_world_and_a_moving_label_view():
    """The R3 notebook's label-window cell: events identical at every window, labelled fraud fixed, the other two buckets move."""
    nb = nbformat.read(ROOT / "notebooks" / "algogen_r3_case_to_scenario.ipynb", 4)
    out = next(
        "".join(o.get("text", "") for o in c.outputs)
        for c in nb.cells
        if c.cell_type == "code" and "label_maturity_days" in c.source and "events_identical" in c.source
    )
    rows = [ln.split() for ln in out.splitlines() if ln.split()[-5:-4] and ln.split()[-5] in ("14", "45", "90")]
    assert len(rows) == 6, out
    assert all(r[-4] == "True" for r in rows)  # events identical at every window
    for case in ("phone_scam", "donation_testing"):
        mine = [r for r in rows if r[0] == case]
        assert len({r[-3] for r in mine}) == 1  # labels that arrived do not depend on the window
        assert len({(r[-2], r[-1]) for r in mine}) > 1  # the window moves fraud between "treated as legitimate" and "unknown"
