"""Guard: the README tagline (line 3) says "large / small / near zero" only where results/results.json says so.

``scripts/render_readme.py`` generates the tagline from the seed-paired naive-minus-honest gaps with named thresholds.
This test re-derives each clause independently from the JSON and compares it with the committed line, then perturbs the
numbers to show the derived wording moves with them (so the check cannot pass vacuously).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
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


def _noise(results: dict, block: str) -> list[str]:
    return [_level(results[block][sc]["gaps"]["label_noise"]) for sc in results["headline_scenarios"]]


def test_tagline_is_one_short_sentence(results):
    line = _tagline_of((ROOT / "README.md").read_text(encoding="utf-8"))
    body = line.strip("*")
    assert body.count(". ") == 0 and body.endswith(".") and body.count(".") == 1
    assert len(body.split()) <= 66, "the tagline grew back into a paragraph"


def test_each_clause_is_rederived_from_the_json(results):
    line = _tagline_of((ROOT / "README.md").read_text(encoding="utf-8"))
    n = len(results["headline_scenarios"])
    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    pit_e = [_level(g) for g in _cells(results, "headline", "events")]
    raw_e = [_level(g) for g in _cells(results, "headline_raw", "events")]
    # clause 1: point-in-time events, then raw events
    if pit_e.count("large"):
        assert f"is large in {words[pit_e.count('large')]} of {words[n]} worlds on point-in-time features" in line
    if not raw_e.count("large"):
        worst = "small" if "small" in raw_e else "near zero"
        assert f"and {worst} on raw columns" in line
    # clause 2: the case metric is a ceiling where honest case recall is at least CASE_CEILING
    ceiling = sum(results["headline"][sc]["case_recall_honest"]["mean"] >= 0.97 for sc in results["headline_scenarios"])
    assert rr.CASE_CEILING == 0.97
    if ceiling:
        where = f"all {words[n]}" if ceiling == n else f"{words[ceiling]} of {words[n]}"
        assert f"case recall is at its ceiling in {where} so it cannot show a gap" in line
        assert "small" not in line.split("case recall")[1].split(",")[0]
    # clause 3: which gaps stay large under BOTH feature sets
    k_noise = sum(a == b == "large" for a, b in zip(_noise(results, "headline"), _noise(results, "headline_raw"), strict=True))
    k_split = sum(a == b == "large" for a, b in zip(pit_e, raw_e, strict=True))
    if k_noise and not k_split:
        assert (
            f"only the label-noise gap (oracle minus matured labels) stays large with both feature sets, "
            f"in {words[k_noise]} of {words[n]} worlds"
        ) in line
    if not k_noise and not k_split:
        assert "no gap stays large with both feature sets" in line
    assert (k_noise > 0) == ("label-noise gap" in line.split("case recall")[1])


def test_thresholds_are_frozen():
    assert (rr.LARGE_GAP, rr.NEAR_ZERO_GAP) == (0.05, 0.015)


def _first(p: dict) -> str:
    return p["headline_scenarios"][0]


def test_perturbing_the_numbers_changes_the_wording(results):
    base = rr.render_tagline(results)
    # 1. make every point-in-time event gap tiny: "large in two of four worlds" must disappear
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["gaps"]["naive_vs_honest"].update(mean=0.001, lo=0.0005, hi=0.0015, crosses_zero=False)
    t = rr.render_tagline(p)
    assert t != base and "is large in" not in t.split(" on point-in-time")[0]
    # 2. make one raw event gap large in a world where the point-in-time gap is large too: the split gap survives both sets
    p = copy.deepcopy(results)
    sc = next(s for s in p["headline_scenarios"] if _level(p["headline"][s]["gaps"]["naive_vs_honest"]) == "large")
    p["headline_raw"][sc]["gaps"]["naive_vs_honest"].update(mean=0.30, lo=0.2, hi=0.4, crosses_zero=False)
    t = rr.render_tagline(p)
    assert t != base and "on raw columns" in t and "near zero on raw" not in t and "random-split gap in one of" in t
    # 3. pull honest case recall below the ceiling in one world: the ceiling count drops and nothing is called "small"
    p = copy.deepcopy(results)
    p["headline"][_first(p)]["case_recall_honest"]["mean"] = 0.80
    t = rr.render_tagline(p)
    assert t != base and "at its ceiling in three of four" in t
    # 4. no world at the ceiling: the clause falls back to the derived level of the whole-case gap
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["case_recall_honest"]["mean"] = 0.5
    t = rr.render_tagline(p)
    assert "ceiling" not in t and "whole-case gap is" in t
    # 5. an interval that includes 0 turns a large cell into near zero
    p = copy.deepcopy(results)
    sc = next(s for s in p["headline_scenarios"] if _level(p["headline"][s]["gaps"]["naive_vs_honest"]) == "large")
    p["headline"][sc]["gaps"]["naive_vs_honest"].update(lo=-0.01, crosses_zero=True)
    assert rr.render_tagline(p) != base
    # 6. a label-noise gap that is near zero in every world removes the survivor clause
    p = copy.deepcopy(results)
    for blk in ("headline", "headline_raw"):
        for sc in p["headline_scenarios"]:
            p[blk][sc]["gaps"]["label_noise"].update(mean=0.0, lo=-0.01, hi=0.01, crosses_zero=True)
    t = rr.render_tagline(p)
    assert "no gap stays large with both feature sets" in t and "label-noise" not in t


def test_docs_index_lead_is_the_generated_tagline(results):
    lead = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert rr.render_tagline(results) + "\n{ .lead }" in lead


def test_render_rewrites_a_stale_tagline(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = readme.split("\n")
    m = re.search(r"large in (\w+) of four", lines[2])
    assert m, lines[2]
    other = "three" if m.group(1) != "three" else "two"
    lines[2] = lines[2].replace(m.group(0), f"large in {other} of four")
    stale = "\n".join(lines)
    assert stale != readme
    block = readme[readme.index(rr.START) : readme.index(rr.END) + len(rr.END)]
    assert rr.apply(stale, block, rr.render_tagline(results)) == readme
