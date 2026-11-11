"""Guard: the README tagline (line 3) says "large / small / near zero" only where results/results.json says so.

``scripts/render_readme.py`` generates the tagline from the seed-paired naive-minus-honest gaps with named thresholds.
This test re-derives each clause independently from the JSON and compares it with the committed line, then perturbs the
numbers to show the derived wording moves with them (so the check cannot pass vacuously).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("render_readme", ROOT / "scripts" / "render_readme.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_readme"] = mod
    spec.loader.exec_module(mod)
    return mod


rr = _load()


@pytest.fixture(scope="module")
def results() -> dict:
    return json.loads((ROOT / "results" / "results.json").read_text())


def _cells(results: dict, block: str, unit: str) -> list[dict]:
    out = []
    for sc in results["headline_scenarios"]:
        h = results[block][sc]
        out.append(h["gaps"]["naive_vs_honest"] if unit == "events" else h["unit_gaps"][unit]["naive_vs_honest"])
    return out


def _level(g: dict) -> str:
    """Independent restatement of the documented rule (thresholds read from the script's named constants)."""
    if g["lo"] <= 0 <= g["hi"] or abs(g["mean"]) < rr.NEAR_ZERO_GAP:
        return "near zero"
    return "large" if g["mean"] >= rr.LARGE_GAP else "small"


def _tagline_of(readme: str) -> str:
    return readme.splitlines()[2]


def test_tagline_is_on_line_3_and_matches_the_generator(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    line = _tagline_of(readme)
    assert line == rr.render_tagline(results), "README line 3 is out of date: run python scripts/render_readme.py"


def test_each_clause_is_rederived_from_the_json(results):
    line = _tagline_of((ROOT / "README.md").read_text(encoding="utf-8"))
    n = len(results["headline_scenarios"])
    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    pit_e = [_level(g) for g in _cells(results, "headline", "events")]
    pit_d = [_level(g) for g in _cells(results, "headline", "dollar_recall")]
    raw_e = [_level(g) for g in _cells(results, "headline_raw", "events")]
    raw_d = [_level(g) for g in _cells(results, "headline_raw", "dollar_recall")]
    cases = [_level(g) for blk in ("headline", "headline_raw") for g in _cells(results, blk, "case_recall")]
    assert pit_e.count("large") and pit_d.count("large"), "the tagline's point-in-time claim needs large cells"
    assert f"large for events in {words[pit_e.count('large')]} of the {words[n]} simulated worlds" in line
    assert f"and large for dollars in {words[pit_d.count('large')]};" in line
    assert "large" not in raw_e + raw_d + cases
    worst = lambda ls: "small" if "small" in ls else "near zero"  # noqa: E731
    assert f"it is {worst(raw_e)} for events and {worst(raw_d)} for dollars in all {words[n]}," in line
    assert f"for whole cases it is {worst(cases)} either way." in line


def test_perturbing_the_numbers_changes_the_wording(results):
    base = rr.render_tagline(results)
    # 1. make every point-in-time event gap tiny: "large for events in two" must disappear
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        g = p["headline"][sc]["gaps"]["naive_vs_honest"]
        g.update(mean=0.001, lo=0.0005, hi=0.0015, crosses_zero=False)
    t = rr.render_tagline(p)
    assert t != base and "large for events" not in t
    # 2. make one raw dollar gap large: the raw clause must switch to the count form
    p = copy.deepcopy(results)
    g = p["headline_raw"][p["headline_scenarios"][0]]["unit_gaps"]["dollar_recall"]["naive_vs_honest"]
    g.update(mean=0.30, lo=0.2, hi=0.4, crosses_zero=False)
    t = rr.render_tagline(p)
    assert t != base and "small for dollars in all" not in t and "large for dollars in one" in t
    # 3. make a whole-case gap large: "small either way" must go
    p = copy.deepcopy(results)
    g = p["headline"][p["headline_scenarios"][0]]["unit_gaps"]["case_recall"]["naive_vs_honest"]
    g.update(mean=0.30, lo=0.2, hi=0.4, crosses_zero=False)
    t = rr.render_tagline(p)
    assert t != base and "small either way" not in t
    # 4. an interval that includes 0 turns a large cell into near zero
    p = copy.deepcopy(results)
    sc = next(s for s in p["headline_scenarios"] if _level(p["headline"][s]["gaps"]["naive_vs_honest"]) == "large")
    p["headline"][sc]["gaps"]["naive_vs_honest"].update(lo=-0.01, crosses_zero=True)
    assert rr.render_tagline(p) != base


def test_render_rewrites_a_stale_tagline(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = readme.split("\n")
    lines[2] = lines[2].replace("large for events in two", "large for events in three")
    stale = "\n".join(lines)
    assert stale != readme
    block = readme[readme.index(rr.START) : readme.index(rr.END) + len(rr.END)]
    assert rr.apply(stale, block, rr.render_tagline(results)) == readme
