"""Guard: every number in the README comes from results/results.json, and the JSON agrees with notebook 01 and the score table.

Sources of truth, in order: ``scripts/make_results.py`` writes results/results.json (headline table, score table);
``scripts/bench_sim.py --json`` writes results/timing_1m.json; ``scripts/render_readme.py`` renders the README's
numbers block from both. The seed mismatch this guards against: the score table once used seed 0 only while the
headline was a mean over three seeds, so the same model showed two different numbers.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_the_creditcard_csv_trap.ipynb"
_CHECK_NUMBERS_ENV = os.environ.get("CHECK_NUMBERS")
CHECK_NUMBERS = Path(_CHECK_NUMBERS_ENV) if _CHECK_NUMBERS_ENV else None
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


@pytest.fixture(scope="module")
def results_md() -> str:
    return (ROOT / "docs" / "results.md").read_text(encoding="utf-8")


def test_results_page_numbers_block_is_rendered_from_the_json(results, timing, results_md):
    cc = json.loads((ROOT / "results" / "creditcard_split.json").read_text())
    block = _load("render_readme").render_block(results, timing, cc, docs=True)
    assert block in results_md, "docs/results.md numbers block differs from results.json: run python scripts/render_readme.py"


def test_render_script_check_mode_agrees():
    rc = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_readme.py"), "--check"], cwd=ROOT).returncode
    assert rc == 0


def test_hero_line_makes_no_unbacked_number_claim(readme):
    first = next(line for line in readme.splitlines() if line.startswith("**"))
    assert not re.search(r"\d", first), first
    assert "lying" not in first


def test_notebook_01_stored_output_shows_the_json_numbers(results):
    """The notebook reads results.json; its stored output must show the same cnp honest recall (mean ± sd) as the JSON."""
    nb = json.loads(NOTEBOOK.read_text())
    text = "\n".join("".join(o.get("data", {}).get("text/markdown", [])) for c in nb["cells"] for o in c.get("outputs", []))
    d = results["headline"]["cnp_card_testing"]["recall_honest"]
    assert f"{d['mean']:.2f} ± {d['sd']:.2f}" in text


def test_score_table_uses_ten_seeds_and_matches_the_headline(results):
    """Score-table gradient-boosting rows are the mean over the same seeds as the headline."""
    assert results["seeds"] == list(range(10))
    csv = pd.read_csv(ROOT / "results" / "score_table.csv")
    md = (ROOT / "results" / "score_table.md").read_text()
    assert "mean of seeds 0, 1, 2, 3, 4, 5, 6, 7, 8, 9" in md
    gb = csv[csv.baseline == results["headline_model"]].set_index(["scenario", "protocol"])
    tags = {"honest_time": "honest", "naive_random": "naive", "matured_labels": "matured", "oracle": "oracle"}
    for sc in SCENARIOS:
        for proto, tag in tags.items():
            for col, key in (("auc", "auc"), ("recall_at_budget", "recall"), ("dollar_recall", "dollar_recall")):
                got = gb.loc[(sc, proto), col]
                assert got == pytest.approx(results["headline"][sc][f"{key}_{tag}"]["mean"], abs=1e-4), (sc, proto, col)


def test_every_gap_interval_flag_matches_its_numbers(results):
    for sc, h in results["headline"].items():
        for name, g in h["gaps"].items():
            assert g["crosses_zero"] == (g["lo"] <= 0 <= g["hi"]), (sc, name)
            assert len(g["per_seed"]) == len(results["seeds"])


def test_json_score_table_equals_the_csv(results):
    csv = pd.read_csv(ROOT / "results" / "score_table.csv")
    assert len(results["score_table"]) == len(csv)
    for rec, (_, row) in zip(results["score_table"], csv.iterrows(), strict=True):
        assert (rec["scenario"], rec["baseline"], rec["protocol"]) == (row.scenario, row.baseline, row.protocol)
        if pd.isna(row.auc):  # a window with one class has no AUC: null in the JSON, empty in the CSV
            assert rec["auc"] is None
        else:
            assert rec["auc"] == pytest.approx(row.auc, abs=1e-5)


def test_one_million_event_timing_is_recorded_and_in_the_results_page(timing, results_md):
    assert timing["n_events"] == 1_000_000
    assert set(timing["seconds_per_scenario"]) >= set(SCENARIOS)
    secs = timing["seconds_per_scenario"].values()
    assert timing["worst_seconds"] == max(secs)
    # docs/results.md prints the measured range and the machine from the JSON: a slower run must change the text, not the data
    assert f"{min(secs):.1f} to {max(secs):.1f} seconds per scenario" in results_md
    assert f"{timing['machine']['cpus']}-CPU" in results_md and str(timing["machine"]["load_avg_1m_at_start"]) in results_md
    assert max(secs) < 3, f"worst scenario took {max(secs)}s; the launch claim is a couple of seconds"


@pytest.mark.skipif(CHECK_NUMBERS is None or not CHECK_NUMBERS.exists(), reason="CHECK_NUMBERS env var not set")
@pytest.mark.parametrize("page", ["README.md", "docs/results.md"])
def test_check_numbers_passes_on_readme_and_results_page(page):
    assert CHECK_NUMBERS is not None
    r = subprocess.run([sys.executable, str(CHECK_NUMBERS), str(ROOT / page)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_json_has_no_nan_and_is_stable_text():
    text = (ROOT / "results" / "results.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert text.endswith("}\n")
