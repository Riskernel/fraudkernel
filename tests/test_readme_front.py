"""Guard: the README front (title to the end of Quickstart) is short, ordered, generated and true to the code.

The front sells the lab in one screen: a value sentence, the byline, badges, four measured highlights, then a three-line
Quickstart. Every table, interval and caveat lives on docs/results.md. These tests fail when the order drifts, the front grows
past its word budget, a highlight number is not backed by the results page, or the README names a command the CLI lacks.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORD_BUDGET = 250
BADGES = (
    "[![License: Apache-2.0]",
    "[![Docs: CC BY 4.0]",
    "[![Python]",
    "[![PyPI]",
    "[![Tests]",
    "[![Open the headline notebook in Colab]",
)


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


@pytest.fixture(scope="module")
def timing() -> dict:
    return json.loads((ROOT / "results" / "timing_1m.json").read_text())


@pytest.fixture(scope="module")
def readme() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results_md() -> str:
    return (ROOT / "docs" / "results.md").read_text(encoding="utf-8")


def _front(text: str) -> str:
    """From the title to the end of the Quickstart section (the next level-2 heading)."""
    start = text.index("# fraudkernel")
    quick = text.index("\n## Quickstart", start)
    nxt = text.find("\n## ", quick + 1)
    return text[start : nxt if nxt != -1 else len(text)]


def test_front_sections_come_in_the_selling_order(readme):
    marks = [
        readme.index("# fraudkernel"),
        readme.index(rr.LEAD_START),
        readme.index("by Amir Shachar, founder of [Riskernel]"),
        *[readme.index(b) for b in BADGES],
        readme.index(rr.HL_START),
        readme.index("\n## Quickstart"),
        readme.index("\n## Results"),
        readme.index(rr.SUM_START),
        readme.index("\n## Missed Signals"),
    ]
    assert marks == sorted(marks) and len(set(marks)) == len(marks), marks
    if "\n## Audit your own model" in readme:
        assert readme.index("\n## Quickstart") < readme.index("\n## Audit your own model") < readme.index("\n## Results")


def test_front_is_under_the_word_budget(readme):
    words = len(_front(readme).split())
    assert words < WORD_BUDGET, f"README front is {words} words, budget {WORD_BUDGET}"


def test_front_holds_no_table_and_one_image(readme):
    front = _front(readme)
    assert not re.search(r"^\|", front, re.M), "tables belong on docs/results.md"
    assert front.count("](https://raw.githubusercontent.com/Riskernel/fraudkernel/main/docs/assets/headline.gif)") == 1


def test_highlights_and_summary_are_generated_from_the_json(results, timing, readme):
    hl = readme[readme.index(rr.HL_START) : readme.index(rr.HL_END) + len(rr.HL_END)]
    assert hl == "\n".join([rr.HL_START, rr.render_highlights(results, timing), rr.HL_END]), "run python scripts/render_readme.py"
    sm = readme[readme.index(rr.SUM_START) : readme.index(rr.SUM_END) + len(rr.SUM_END)]
    assert sm == "\n".join([rr.SUM_START, rr.render_summary(results), rr.SUM_END]), "run python scripts/render_readme.py"


def test_highlights_are_four_bullets_with_the_documented_wording(results, timing):
    v = rr.highlight_values(results)
    text = rr.render_highlights(results, timing)
    bullets = [line for line in text.splitlines() if line.startswith("- ")]
    assert len(bullets) == 4
    assert text.splitlines()[0].startswith("![Animated chart: recall at a ") and text.splitlines()[0].endswith(
        "(https://raw.githubusercontent.com/Riskernel/fraudkernel/main/docs/assets/headline.gif)"
    )
    assert bullets[0].startswith("- In `promo_abuse`, a model with AUC ") and f"AUC {v['promo_auc']:.2f} " in bullets[0]
    assert f"fills a 1% alert queue with fraud yet catches only {v['promo_dollar']:.0%} of the fraud dollars." in bullets[0]
    assert "hand rules catch" in bullets[1] and "gradient boosting catches" in bullets[1] and f"{v['cnp_gb']:.0%}" in bullets[1]
    assert bullets[2] == (
        "- In `ato_payout_change` (account takeover), fraud missing from the labels (unreported or unreviewed) costs the model "
        f"{round(v['ato_noise'] * 100)} points of event recall."
    )
    assert f"overstates recall by {round(v['cnp_split'] * 100)} points" in bullets[3]


def test_promo_sentence_reads_as_the_queue_cap_only_when_recall_is_pinned_at_it(results, timing):
    hp = results["headline"]["promo_abuse"]
    assert hp["recall_honest"]["mean"] >= hp["max_recall"]["mean"] - rr.PIN_MARGIN, "the shipped result is pinned at the cap"
    pinned = rr.render_highlights(results, timing)
    assert "fills a 1% alert queue with fraud yet catches only" in pinned and "caught only" not in pinned
    low = json.loads(json.dumps(results))
    low["headline"]["promo_abuse"]["recall_honest"]["mean"] = hp["max_recall"]["mean"] - 5 * rr.PIN_MARGIN
    text = rr.render_highlights(low, timing)
    v = rr.highlight_values(low)
    assert f"caught only {v['promo_dollar']:.0%} of the fraud dollars at a 1% alert queue." in text and "fills a" not in text
    edge = json.loads(json.dumps(results))
    edge["headline"]["promo_abuse"]["recall_honest"]["mean"] = hp["max_recall"]["mean"] - rr.PIN_MARGIN - 0.001
    assert "caught only" in rr.render_highlights(edge, timing)


def test_summary_auc_range_has_three_decimals(results):
    auc = [results["headline"][sc]["auc_honest"]["mean"] for sc in results["headline_scenarios"]]
    assert f"Honest AUC runs from {min(auc):.3f} to {max(auc):.3f}, and" in rr.render_summary(results)


def test_hand_rules_below_one_percent_read_as_under_one_percent(results, timing):
    v = rr.highlight_values(results)
    assert v["cnp_rules"] < 0.01 and "hand rules catch under 1% of fraud events" in rr.render_highlights(results, timing)
    bumped = dict(results)
    bumped["score_table"] = [
        {**r, "recall_at_budget": 0.37}
        if (r["scenario"], r["protocol"], r["baseline"]) == ("cnp_card_testing", "honest_time", "hand_rules")
        else r
        for r in results["score_table"]
    ]
    assert "hand rules catch 37% of fraud events" in rr.render_highlights(bumped, timing)


def test_every_highlight_number_is_on_the_results_page_at_two_decimals(results, results_md):
    v = rr.highlight_values(results)
    assert "Where the front-page numbers come from" in results_md
    for key, val in v.items():
        assert f"| {rr._prov_value(val)} |" in results_md, key
    for key in ("headline.promo_abuse.auc_honest.mean", "headline.promo_abuse.dollar_recall_honest.mean"):
        assert key in results_md
    assert "headline.ato_payout_change.gaps.label_noise.mean" in results_md
    assert "headline.cnp_card_testing.gaps.naive_vs_honest.mean" in results_md


def test_highlight_values_move_with_the_json(results, timing):
    moved = json.loads(json.dumps(results))
    moved["headline"]["promo_abuse"]["auc_honest"]["mean"] = 0.5
    assert "a model with AUC 0.50 " in rr.render_highlights(moved, timing)
    assert "a model with AUC 0.50 " not in rr.render_highlights(results, timing)


def _commands(text: str) -> set[str]:
    """Words after 'fraudkernel ' where the command starts a code span or a code line (options such as --help are skipped)."""
    spans = re.findall(r"`([^`\n]+)`", text)
    fenced = re.findall(r"^```[a-z]*\n(.*?)^```", text, re.M | re.S)
    lines = [ln for block in fenced for ln in block.splitlines()] + spans
    found = set()
    for ln in lines:
        m = re.match(r"\s*(?:\$ )?fraudkernel\s+([A-Za-z][\w-]*)", ln)
        if m:
            found.add(m.group(1))
    return found


def test_command_extractor_finds_spans_and_code_lines():
    text = (
        "Run `fraudkernel audit` or `fraudkernel nonsense x`.\n\n"
        "```bash\npip install fraudkernel\nfraudkernel simulate cnp_card_testing  # world\nfraudkernel --help\n```\n"
        "fraudkernel is a lab; `fraudkernel.eval`.\n"
    )
    assert _commands(text) == {"audit", "nonsense", "simulate"}


def test_every_fraudkernel_command_in_the_readme_is_a_real_subcommand(readme):
    sys.path.insert(0, str(ROOT / "src"))
    from fraudkernel.cli import _build_parser

    parser = _build_parser()
    choices = next(a.choices for a in parser._actions if getattr(a, "choices", None) and a.dest == "command")
    named = _commands(readme)
    assert named, "the README should show at least one fraudkernel command"
    assert named <= set(choices), f"README names commands the CLI lacks: {sorted(named - set(choices))}"
    assert {"audit", "simulate"} <= named, "the Quickstart shows audit and simulate"
