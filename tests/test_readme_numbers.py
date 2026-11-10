"""Guard: every number in the README comes from results/results.json, and the JSON agrees with notebook 01 and the score table.

Sources of truth, in order: ``scripts/make_results.py`` writes results/results.json (headline table, score table);
``scripts/bench_sim.py --json`` writes results/timing_1m.json; ``scripts/render_readme.py`` renders the README's
numbers block from both. The seed mismatch this guards against: the score table once used seed 0 only while the
headline was a mean over three seeds, so the same model showed two different numbers.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb"
CHECK_NUMBERS = Path.home() / "Projects/riskernel/marketing/fraudkernel-launch/check_numbers.py"
SCENARIOS = ["app_scam_mules", "ato_payout_change", "cnp_card_testing", "promo_abuse"]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads((ROOT / "results" / "results.json").read_text())


@pytest.fixture(scope="module")
def timing() -> dict:
    return json.loads((ROOT / "results" / "timing_1m.json").read_text())


@pytest.fixture(scope="module")
def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def _notebook_table() -> dict[str, dict[str, float]]:
    """Notebook 01's stored 'Mean over 3 seeds' markdown table, parsed."""
    nb = json.loads(NOTEBOOK.read_text())
    for cell in nb["cells"]:
        for out in cell.get("outputs", []):
            md = "".join(out.get("data", {}).get("text/markdown", []))
            if "Mean over 3 seeds" not in md:
                continue
            table = {}
            for line in md.splitlines():
                cells = [c.strip() for c in line.strip("|").split("|")]
                if cells and cells[0] in SCENARIOS:
                    v = [float(c.rstrip("%")) / (100 if c.endswith("%") else 1) for c in cells[1:]]
                    table[cells[0]] = {
                        "auc_naive": v[0], "auc_honest": v[1], "recall_naive": v[2], "recall_honest": v[3],
                        "max_recall_naive": v[4], "max_recall_honest": v[5], "test_prevalence_naive": v[6],
                        "test_prevalence_honest": v[7], "dollar_recall_honest": v[8],
                    }  # fmt: skip
            return table
    raise AssertionError("notebook 01 headline table not found")


def test_readme_numbers_block_is_rendered_from_the_json(results, timing, readme):
    block = _load("render_readme").render_block(results, timing)
    assert block in readme, "README numbers block differs from results.json: run python scripts/render_readme.py"


def test_render_script_check_mode_agrees():
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_readme.py"), "--check"], cwd=ROOT).returncode
    assert rc == 0


def test_hero_line_number_is_the_json_number(results, readme):
    m = re.search(r"\*\*Your (\d\.\d+) AUC fraud model is lying to you\.\*\*", readme)
    assert m, "hero line not found"
    assert m.group(1) == f"{results['headline']['app_scam_mules']['auc_honest']:.3f}"


def test_json_headline_matches_notebook_01(results):
    nb = _notebook_table()
    assert set(nb) == set(SCENARIOS) == set(results["headline"])
    for sc, row in nb.items():
        for key, want in row.items():
            got = results["headline"][sc][key]
            tol = 0.0051 if key.startswith("test_prevalence") else 0.0006  # notebook prints 2 percent digits, 3 decimals
            assert abs(got - want) <= tol, f"{sc}.{key}: json {got} vs notebook {want}"


def test_score_table_uses_the_same_seeds_as_the_headline(results):
    """The seed mismatch: score table GB rows must equal the headline (both mean over the same seeds)."""
    assert results["seeds"] == [0, 1, 2]
    csv = pd.read_csv(ROOT / "results" / "score_table.csv")
    md = (ROOT / "results" / "score_table.md").read_text()
    assert "mean of seeds 0, 1, 2" in md
    gb = csv[csv.baseline == results["headline_model"]].set_index(["scenario", "protocol"])
    for sc in SCENARIOS:
        for proto, tag in (("honest_time", "honest"), ("naive_random", "naive")):
            for col, key in (
                ("auc", "auc"),
                ("recall_at_budget", "recall"),
                ("dollar_recall", "dollar_recall"),
                ("fp_per_tp", "fp_per_tp"),
            ):
                got = gb.loc[(sc, proto), col]
                assert got == pytest.approx(results["headline"][sc][f"{key}_{tag}"], abs=1e-4), (sc, proto, col)


def test_json_score_table_equals_the_csv(results):
    csv = pd.read_csv(ROOT / "results" / "score_table.csv")
    assert len(results["score_table"]) == len(csv)
    for rec, (_, row) in zip(results["score_table"], csv.iterrows(), strict=True):
        assert (rec["scenario"], rec["baseline"], rec["protocol"]) == (row.scenario, row.baseline, row.protocol)
        assert rec["auc"] == pytest.approx(row.auc, abs=1e-5)


def test_one_million_event_timing_is_recorded_and_in_the_readme(timing, readme):
    assert timing["n_events"] == 1_000_000
    assert set(timing["seconds_per_scenario"]) >= set(SCENARIOS)
    worst = timing["worst_seconds"]
    assert worst == max(timing["seconds_per_scenario"].values())
    # the launch-claims wording is "about 2 seconds for a million events": a slower run must change the text, not the data
    assert f"in about {round(worst)} seconds per scenario" in readme
    assert round(worst) == 2, f"worst scenario took {worst}s; the allowed claim is about 2 seconds"


@pytest.mark.skipif(not CHECK_NUMBERS.exists(), reason="riskernel checkout absent (CI): check_numbers.py lives there")
def test_check_numbers_passes_on_readme():
    r = subprocess.run([sys.executable, str(CHECK_NUMBERS), str(ROOT / "README.md")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_json_has_no_nan_and_is_stable_text():
    text = (ROOT / "results" / "results.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert text.endswith("}\n")
