"""Guard: the README first screen says "large / small / near zero" only where results/results.json says so.

``scripts/render_readme.py`` generates the first screen (one plain sentence on what fraudkernel is, the most robust finding,
then a bullet list of findings) from the seed-paired gaps with named thresholds. This test re-derives each bullet
independently from the JSON and compares it with the committed text, then perturbs the numbers (both ways for the
regularised arm) to show the derived wording moves with them, so the check cannot pass vacuously.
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


def _noise(results: dict, block: str) -> list[str]:
    return [_level(results[block][sc]["gaps"]["label_noise"]) for sc in results["headline_scenarios"]]


def _lead_of(text: str) -> str:
    return text[text.index(rr.LEAD_START) : text.index(rr.LEAD_END) + len(rr.LEAD_END)]


def _bullets(results: dict) -> list[str]:
    return rr.render_findings(results)


def _tuned(results: dict, **gap: dict):
    """A copy of ``results`` with a regularised arm: the default arm's numbers, then the given overrides per gap name."""
    p = copy.deepcopy(results)
    p["headline_tuned"] = copy.deepcopy(p["headline"])
    for sc in p["headline_scenarios"]:
        for gname, upd in gap.items():
            p["headline_tuned"][sc]["gaps"][gname].update(upd)
    return p


def test_first_screen_is_the_plain_statement_then_the_generated_findings(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    assert lines[0] == "# fraudkernel" and lines[2].startswith("<!-- lead:start")
    assert lines[3] == f"**{rr.STATEMENT}**", "line 4 must say plainly what fraudkernel is"
    lead = _lead_of(readme)
    assert lead == "\n".join([rr.LEAD_START, rr.render_lead(results), rr.LEAD_END]), "run python scripts/render_readme.py"
    assert "by Amir Shachar, founder of [Riskernel](https://riskernel.com/?r=gh-fraudkernel)." in readme  # byline kept
    assert readme.index(rr.LEAD_END) < readme.index("The open lab for production fraud data science, by Amir Shachar")


def test_statement_names_the_four_parts_and_no_number():
    for part in ("simulator", "evaluation protocols", "audit", "Algogen recipes"):
        assert part in rr.STATEMENT
    assert not re.search(r"\d", rr.STATEMENT) and "\u2122" not in rr.STATEMENT


def test_findings_are_a_short_bullet_list(results):
    bullets = _bullets(results)
    assert 3 <= len(bullets) <= 6 and all(b.endswith(".") for b in bullets)
    lead = rr.render_lead(results)
    assert lead.count("\n- ") == len(bullets)


def test_each_bullet_is_rederived_from_the_json(results):
    bullets = _bullets(results)
    n = len(results["headline_scenarios"])
    words = {1: "one", 2: "two", 3: "three", 4: "four"}
    pit_e = [_level(g) for g in _cells(results, "headline", "events")]
    raw_e = [_level(g) for g in _cells(results, "headline_raw", "events")]
    # bullet 1: point-in-time events, then raw events
    if pit_e.count("large"):
        assert f"is large in {words[pit_e.count('large')]} of {words[n]} worlds on point-in-time features" in bullets[0]
    if not raw_e.count("large"):
        worst = "small" if "small" in raw_e else "near zero"
        assert f"and {worst} on raw columns" in bullets[0]
    # bullet 2: the case metric is a ceiling where honest case recall is at least CASE_CEILING
    ceiling = sum(results["headline"][sc]["case_recall_honest"]["mean"] >= 0.97 for sc in results["headline_scenarios"])
    assert rr.CASE_CEILING == 0.97
    if ceiling:
        where = f"all {words[n]}" if ceiling == n else f"{words[ceiling]} of {words[n]}"
        assert f"Case recall is at its ceiling in {where} worlds, so it cannot show a gap" in bullets[1]
        assert "small" not in bullets[1]
    # bullet 3: which gaps stay large under BOTH feature sets
    k_noise = sum(a == b == "large" for a, b in zip(_noise(results, "headline"), _noise(results, "headline_raw"), strict=True))
    k_split = sum(a == b == "large" for a, b in zip(pit_e, raw_e, strict=True))
    if k_noise and not k_split:
        assert (
            f"Only the label-noise gap (oracle minus matured labels) stays large with both feature sets, "
            f"in {words[k_noise]} of {words[n]} worlds"
        ) in bullets[2]
    if not k_noise and not k_split:
        assert "No gap stays large with both feature sets" in bullets[2]
    assert (k_noise > 0) == ("label-noise gap" in bullets[2])


def test_thresholds_are_frozen():
    assert (rr.LARGE_GAP, rr.NEAR_ZERO_GAP) == (0.05, 0.015)


def _first(p: dict) -> str:
    return p["headline_scenarios"][0]


def test_perturbing_the_numbers_changes_the_wording(results):
    base = rr.render_findings(results)
    # 1. make every point-in-time event gap tiny: "large in two of four worlds" must disappear
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["gaps"]["naive_vs_honest"].update(mean=0.001, lo=0.0005, hi=0.0015, crosses_zero=False)
    t = rr.render_findings(p)[0]
    assert t != base[0] and "is large in" not in t.split(" on point-in-time")[0]
    # 2. make one raw event gap large in a world where the point-in-time gap is large too: the split gap survives both sets
    p = copy.deepcopy(results)
    sc = next(s for s in p["headline_scenarios"] if _level(p["headline"][s]["gaps"]["naive_vs_honest"]) == "large")
    p["headline_raw"][sc]["gaps"]["naive_vs_honest"].update(mean=0.30, lo=0.2, hi=0.4, crosses_zero=False)
    b = rr.render_findings(p)
    assert b[0] != base[0] and "near zero on raw" not in b[0] and "random-split gap in one of" in b[2]
    # 3. pull honest case recall below the ceiling in one world: the ceiling count drops and nothing is called "small"
    p = copy.deepcopy(results)
    p["headline"][_first(p)]["case_recall_honest"]["mean"] = 0.80
    t = rr.render_findings(p)[1]
    assert t != base[1] and "at its ceiling in three of four" in t
    # 4. no world at the ceiling: the bullet falls back to the derived level of the whole-case gap
    p = copy.deepcopy(results)
    for sc in p["headline_scenarios"]:
        p["headline"][sc]["case_recall_honest"]["mean"] = 0.5
    t = rr.render_findings(p)[1]
    assert "ceiling" not in t and "whole-case gap is" in t
    # 5. an interval that includes 0 turns a large cell into near zero
    p = copy.deepcopy(results)
    sc = next(s for s in p["headline_scenarios"] if _level(p["headline"][s]["gaps"]["naive_vs_honest"]) == "large")
    p["headline"][sc]["gaps"]["naive_vs_honest"].update(lo=-0.01, crosses_zero=True)
    assert rr.render_findings(p) != base
    # 6. a label-noise gap that is near zero in every world removes the survivor clause
    p = copy.deepcopy(results)
    for blk in ("headline", "headline_raw"):
        for sc in p["headline_scenarios"]:
            p[blk][sc]["gaps"]["label_noise"].update(mean=0.0, lo=-0.01, hi=0.01, crosses_zero=True)
    t = rr.render_findings(p)[2]
    assert "No gap stays large with both feature sets" in t and "label-noise" not in t


def test_most_robust_sentence_follows_the_cells(results):
    base = rr.most_robust(results)
    assert base.startswith("The most robust result is ") and "interval excluding 0" in base
    # every gap near zero everywhere: the sentence says no gap is large
    p = copy.deepcopy(results)
    for blk in ("headline", "headline_raw", "headline_tuned"):
        for sc in p["headline_scenarios"] if blk in p else []:
            for g in p[blk][sc]["gaps"].values():
                g.update(mean=0.0, lo=-0.01, hi=0.01, crosses_zero=True)
    assert rr.most_robust(p).startswith("No protocol gap is large in any world")
    # a regularised arm adds a column of cells to the count
    untuned = copy.deepcopy(results)
    untuned.pop("headline_tuned", None)
    t = _tuned(untuned)
    assert "the regularised model" in rr.most_robust(t) and rr.most_robust(t) != rr.most_robust(untuned)


def test_regularised_arm_is_absent_from_the_bullets_without_headline_tuned(results):
    p = copy.deepcopy(results)
    p.pop("headline_tuned", None)
    assert not any("regularised" in b for b in rr.render_findings(p))
    assert rr.render_tuned(p) == ""


def test_regularised_arm_gap_shrinks(results):
    """Label noise costs much less with the regularised model: the bullet says smaller and quotes both gaps."""
    sc = max(results["headline_scenarios"], key=lambda s: results["headline"][s]["gaps"]["label_noise"]["mean"])
    base = results["headline"][sc]["gaps"]["label_noise"]
    p = _tuned(results, label_noise={"mean": 0.002, "lo": -0.01, "hi": 0.014, "crosses_zero": True})
    bullet = next(b for b in rr.render_findings(p) if "regularised" in b)
    assert "label-noise gap is near zero" in bullet and f"In `{sc}`" in bullet
    assert "not detected with the regularised model" in bullet or "smaller with the regularised model" in bullet
    assert f"{base['mean']:+.2f}" in bullet
    # a clearly smaller but still large gap reads "smaller"
    p = _tuned(results, label_noise={"mean": base["mean"] - 0.10, "lo": 0.05, "hi": 0.2, "crosses_zero": False})
    assert "smaller with the regularised model" in next(b for b in rr.render_findings(p) if "regularised" in b)


def test_regularised_arm_gap_does_not_shrink(results):
    sc = max(results["headline_scenarios"], key=lambda s: results["headline"][s]["gaps"]["label_noise"]["mean"])
    base = results["headline"][sc]["gaps"]["label_noise"]
    same = _tuned(results, label_noise={k: base[k] for k in ("mean", "lo", "hi", "crosses_zero")})
    assert "about the same with the regularised model" in next(b for b in rr.render_findings(same) if "regularised" in b)
    larger = _tuned(results, label_noise={"mean": base["mean"] + 0.10, "lo": 0.1, "hi": 0.3, "crosses_zero": False})
    bullet = next(b for b in rr.render_findings(larger) if "regularised" in b)
    assert "larger with the regularised model" in bullet and "label-noise gap is large in" in bullet
    # and the tagline-level sentence counts the new arm as a column of cells
    assert "the regularised model" in rr.most_robust(larger)


def test_regularised_table_has_one_row_per_world_and_both_models(results):
    p = _tuned(results)
    text = rr.render_tuned(p)
    for sc in p["headline_scenarios"]:
        assert f"| `{sc}` |" in text
    assert "label noise, regularised" in text and "naive minus honest, default" in text
    assert text in rr.render_block(p, {"worst_seconds": 12.0})


def test_docs_index_lead_is_the_generated_first_screen(results):
    text = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert _lead_of(text) == "\n".join([rr.LEAD_START, rr.render_lead(results, docs=True), rr.LEAD_END])
    assert f"**{rr.STATEMENT}**\n{{ .lead }}" in text


def test_render_rewrites_a_stale_lead(results):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    m = re.search(r"is large in (\w+) of four", readme)
    assert m, "the shipped results should have a world with a large random-split gap"
    other = "three" if m.group(1) != "three" else "two"
    stale = readme.replace(m.group(0), f"is large in {other} of four", 1)
    assert stale != readme
    block = readme[readme.index(rr.START) : readme.index(rr.END) + len(rr.END)]
    assert rr.apply(stale, block, rr.render_lead(results)) == readme
